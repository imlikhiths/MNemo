# query/coverage_qa.py and evaluation/state_probes.py: answer parsing, the coverage rule, state probes and beliefs.
from datetime import timedelta

from query.coverage_qa import engram, parse
from evaluation.questions import Question
from evaluation.recording import CLOCK0, Part, Recording, _subtract
from evaluation.state_probes import probes, reports, state_scores, truth_changes
from evaluation.truth import Event


def _rec(off=()):
    parts = [Part("v", "v.mp4", 0, 1800, 0)]
    return Recording("s", "ADL", "p", "test", parts, _subtract(parts, list(off)), 1800, list(off), [], bool(off))


def _row(t, verb, obj):
    return {"t": t, "t_end": t + 4, "ts_start": CLOCK0 + timedelta(seconds=t), "ts_end": CLOCK0 + timedelta(seconds=t + 4),
            "verb": verb, "object": obj, "where": None, "place": "kitchen"}


class LLM:
    def __init__(self, reply):
        self.reply, self.prompts = reply, []

    def chat(self, prompt, max_new_tokens=60):
        self.prompts.append(prompt)
        return self.reply


def test_parse():
    assert parse("YES, at 09:14:05.", "yesno")["answer"] == "yes"
    assert parse("No. I did not see it.", "yesno")["answer"] == "no"
    assert parse("CAN'T TELL - the log ...", "yesno")["answer"] == "cant_tell"
    assert parse("I didn't see that in my records.", "yesno")["answer"] == "no"
    assert parse("09:14:05 - you took it", "when") == {"answer": "time", "t": 14 * 60 + 5.0, "parsed": True}
    assert parse("Yes, at 09:14", "when")["t"] == 14 * 60.0
    assert parse("Not sure", "yesno") == {"answer": "cant_tell", "parsed": False}


def test_coverage_rule_turns_an_unseen_no_into_cant_tell():
    q = Question("q", "s", "medicine", "today", "yesno", "Did I take my medicine today?", 1800, 0, "yes", [(600, 615)])
    rows = [_row(100, "drinks", "water")]
    full = engram(q, _rec(), rows, LLM("NO, nothing about medicine."), cov=True)
    assert full["answer"] == "no" and full["rule"] is None                  # everything was seen: NO stands
    gap = engram(q, _rec(off=[(590, 640)]), rows, LLM("NO"), cov=True)
    assert gap["answer"] == "cant_tell" and gap["rule"] == [(590.0, 640.0)]
    binary = engram(q, _rec(off=[(590, 640)]), rows, LLM("NO"), cov=False)
    assert binary["answer"] == "no"                                          # the draft's behaviour


def test_coverage_rule_uses_intake_flags_without_an_intake_row():
    q = Question("q", "s", "drink", "today", "yesno", "Did I drink anything today?", 1800, 0, "no", [])
    rows = [_row(100, "picks up", "cup")]
    flagged = engram(q, _rec(), rows, LLM("NO"), cov=True, flags={25: True})          # window 25 = 100-104 s
    assert flagged["answer"] == "cant_tell"
    rows2 = rows + [_row(104, "drinks", "water")]
    explained = engram(q, _rec(), rows2, LLM("NO"), cov=True, flags={25: True})       # the diary has the drink
    assert explained["answer"] == "no"


def test_last_time_answer_is_not_trusted_if_later_footage_was_missed():
    q = Question("q", "s", "drink", "last", "when", "When did I last drink anything?", 1800, 0, "yes",
                 [(300, 310), (900, 910)])
    rows = [_row(300, "drinks", "water")]
    a = engram(q, _rec(off=[(890, 920)]), rows, LLM("09:05:00 - you drank water"), cov=True)
    assert a["answer"] == "cant_tell"
    b = engram(q, _rec(off=[(100, 200)]), rows, LLM("09:05:00"), cov=True)            # the gap was earlier
    assert b["answer"] == "time" and b["t"] == 300.0


def test_prompt_contains_only_rows_of_the_asked_period():
    q = Question("q", "s", "drink", "after", "yesno", "Did I drink anything after 9:10?", 1800, 600, "yes", [])
    llm = LLM("YES")
    engram(q, _rec(), [_row(100, "drinks", "tea"), _row(700, "drinks", "water")], llm)
    assert "water" in llm.prompts[0] and "tea" not in llm.prompts[0]


def test_state_truth_probes_and_beliefs():
    evs = [Event(10, 12, "open", "fridge", None, ""), Event(60, 62, "close", "fridge", None, ""),
           Event(20, 21, "turn-on", "tap", None, ""), Event(30, 31, "turn-off", "tap", None, ""),
           Event(40, 41, "open", "drawer", None, "")]
    ch = truth_changes(evs)
    assert ch == {"fridge": [(12, "open"), (62, "closed")], "tap": [(21, "on"), (31, "off")]}
    rec = Recording("c", "EPIC-KITCHENS-100", "p", "test", [Part("v", "f", 0, 100, 0)], [Part("v", "f", 0, 100, 0)], 100)
    pr = probes(rec, ch, step=10)
    assert ("fridge", 22, "open") in pr and ("fridge", 72, "closed") in pr and not any(t == 62 for _, t, _ in pr)
    # captions: "opens fridge" row only; state memory: also a STATE line "fridge = closed" at 64 s
    rows = [{"t": 8, "t_end": 12, "verb": "opens", "object": "fridge"}]
    win = [{"called": True, "text": "STATE: fridge = closed", "t": 60, "seconds": 4.0}]
    cap, mem = reports([], rows), reports(win, rows)
    fridge = [p for p in pr if p[0] == "fridge"]
    assert state_scores(fridge, cap)["recall_closed_off"] == 0.0              # never learns that it was closed
    assert state_scores(fridge, mem)["balanced_accuracy"] == 1.0
    assert state_scores(fridge, cap)["false_closed"] == 0.0
