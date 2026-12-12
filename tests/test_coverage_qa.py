# query/coverage_qa.py: answer parsing and the coverage rule.
from datetime import timedelta

from query.coverage_qa import diary_verdict, engram, parse, unseen_share, with_coverage
from evaluation.questions import Question
from evaluation.recording import CLOCK0, Part, Recording, _subtract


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
    q = Question("q", "s", "eat", "today", "yesno", "Did I eat anything today?", 1800, 0, "yes", [(600, 615)])
    rows = [_row(100, "drinks", "water")]
    full = engram(q, _rec(), rows, LLM("NO, nothing about eating."), cov=True)
    assert full["answer"] == "no" and full["rule"] is None                  # everything was seen: NO stands
    gap = engram(q, _rec(off=[(590, 1200)]), rows, LLM("NO"), cov=True)     # 610 of 1800 s unfilmed: 34%
    assert gap["answer"] == "cant_tell" and gap["rule"] == [(590.0, 1200.0)]
    short = engram(q, _rec(off=[(590, 640)]), rows, LLM("NO"), cov=True)    # 50 s: 3%, under 30% (A0.14, A0.15)
    assert short["answer"] == "no" and short["rule"] is None
    binary = engram(q, _rec(off=[(590, 1200)]), rows, LLM("NO"), cov=False)
    assert binary["answer"] == "no"                                          # the draft's behaviour
    yes = engram(q, _rec(off=[(0, 1800)]), rows, LLM("YES"), cov=True)
    assert yes["answer"] == "yes"                                            # a YES is never changed


def test_coverage_rule_border_is_30_percent_of_the_checked_period():
    q = Question("q", "s", "drink", "after", "yesno", "Did I drink anything after 9:10?", 1600, 600, "no", [])
    no = {"answer": "no", "parsed": True}
    assert with_coverage(q, no, _rec(off=[(700, 1000)]), [])["answer"] == "cant_tell"    # 300 of 1000 s: exactly 30%
    assert with_coverage(q, no, _rec(off=[(700, 999)]), [])["answer"] == "no"            # 29.9%
    assert with_coverage(q, no, _rec(off=[(100, 590)]), [])["answer"] == "no"            # before the asked period
    assert unseen_share([(700, 800), (750, 900), (1500, 2000)], 600, 1600) == 0.3        # overlaps once, clipped


def test_intake_flags_without_an_intake_row_the_plans_first_wording():
    # not used by ENGRAM-cov (A0.14); kept to measure the plan's first wording, which counts any unseen time
    q = Question("q", "s", "drink", "today", "yesno", "Did I drink anything today?", 1800, 0, "no", [])
    no = {"answer": "no", "parsed": True}
    rows = [_row(100, "picks up", "cup")]
    flagged = with_coverage(q, no, _rec(), rows, flags={25: True}, min_unseen=0.0)    # window 25 = 100-104 s
    assert flagged["answer"] == "cant_tell"
    rows2 = rows + [_row(104, "drinks", "water")]
    explained = with_coverage(q, no, _rec(), rows2, flags={25: True}, min_unseen=0.0)  # the diary has the drink
    assert explained["answer"] == "no"
    assert with_coverage(q, no, _rec(), rows, flags={25: True})["answer"] == "no"      # 4 s of 1800: under 30%


def test_last_time_answer_is_not_trusted_if_later_footage_was_missed():
    q = Question("q", "s", "drink", "last", "when", "When did I last drink anything?", 1800, 0, "yes",
                 [(300, 310), (900, 910)])
    rows = [_row(300, "drinks", "water")]
    a = engram(q, _rec(off=[(890, 1400)]), rows, LLM("09:05:00 - you drank water"), cov=True)
    assert a["answer"] == "cant_tell"                                                # 510 of the 1499 s after it: 34%
    b = engram(q, _rec(off=[(100, 200)]), rows, LLM("09:05:00"), cov=True)            # the gap was earlier
    assert b["answer"] == "time" and b["t"] == 300.0


def test_prompt_contains_only_rows_of_the_asked_period():
    q = Question("q", "s", "drink", "after", "yesno", "Did I drink anything after 9:10?", 1800, 600, "yes", [])
    llm = LLM("YES")
    engram(q, _rec(), [_row(100, "drinks", "tea"), _row(700, "drinks", "water")], llm)
    assert "water" in llm.prompts[0] and "tea" not in llm.prompts[0]


def test_the_models_own_cant_tell_is_a_no_and_only_the_rule_says_cant_tell():
    q = Question("q", "s", "drink", "after", "yesno", "Did I drink anything after 9:10?", 1600, 600, "no", [])
    said = engram(q, _rec(), [], LLM("CAN'T TELL - the log does not mention drinking."))
    assert said["answer"] == "no" and said["said"] == "cant_tell"                     # A0.15
    gap = engram(q, _rec(off=[(700, 1100)]), [], LLM("CAN'T TELL"), cov=True)           # 40% not filmed
    assert gap["answer"] == "cant_tell" and gap["rule"]
    assert diary_verdict({"answer": "cant_tell", "parsed": False})["answer"] == "cant_tell"   # unreadable stays
    assert diary_verdict({"answer": "yes", "parsed": True}) == {"answer": "yes", "parsed": True}


def test_about_medicine_a_no_is_always_cant_tell_but_a_yes_or_a_time_stays():
    q = Question("q", "s", "medicine", "after", "yesno", "Did I take my medicine after 9:10?", 1600, 600, "no", [])
    for said in ("NO", "CAN'T TELL"):
        a = engram(q, _rec(), [], LLM(said), cov=True)
        assert a["answer"] == "cant_tell" and a["rule"] == "medicine"                  # A0.17
        assert engram(q, _rec(), [], LLM(said))["answer"] == "no"                      # ENGRAM-binary keeps its NO
    assert engram(q, _rec(), [], LLM("YES"), cov=True)["answer"] == "yes"
    gap = engram(q, _rec(off=[(700, 1100)]), [], LLM("NO"), cov=True)
    assert gap["answer"] == "cant_tell" and gap["rule"] == [(700.0, 1100.0)]           # the camera was off: say that
    w = Question("q", "s", "medicine", "last", "when", "When did I last take my medicine?", 1600, 0, "yes", [(1, 2)])
    assert engram(w, _rec(), [], LLM("NO"), cov=True)["answer"] == "cant_tell"
    assert engram(w, _rec(), [], LLM("09:05:00"), cov=True)["answer"] == "time"
