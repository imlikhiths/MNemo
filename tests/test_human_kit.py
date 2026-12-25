# evaluation/human/kit.py (people's judgements) and the rule "one event per act" in evaluation/truth.py
import pytest

from evaluation.human.kit import kappa, merge_moments, question_problems
from evaluation.recording import Part, Recording
from evaluation.truth import charades_events, event_id


def test_kappa_is_one_for_the_same_answers_and_zero_for_chance():
    a = {"1": "clear", "2": "no", "3": "clear", "4": "no"}
    assert kappa(a, dict(a)) == 1.0
    assert kappa(a, {"1": "clear", "2": "clear", "3": "no", "4": "no"}) == 0.0
    # 50 items, 35 agreed, the textbook example: p_o 0.7, p_e 0.5 → 0.4
    x = {str(i): "clear" if i < 25 else "no" for i in range(50)}
    y = {str(i): "clear" if i < 20 or 25 <= i < 35 else "no" for i in range(50)}
    assert kappa(x, y) == pytest.approx(0.4)


def test_kappa_uses_only_the_clips_both_people_judged():
    assert kappa({"1": "clear", "2": "no", "9": "hint"}, {"1": "clear", "2": "no"}) == 1.0
    with pytest.raises(ValueError):
        kappa({"1": "clear"}, {"2": "clear"})


def test_the_less_visible_answer_counts():
    a = {"1": "clear", "2": "hint", "3": "clear", "4": "clear", "5": "no"}
    b = {"1": "clear", "2": "clear", "3": "no", "4": "other"}
    assert merge_moments(a, b) == {"1": "clear", "2": "hint", "3": "no", "4": "other"}


def _q(kind, question="Did I wash a cup?", other="Was a cup cleaned by me?", t=(10, 20)):
    return {"kind": kind, "question": question, "other_words": other, "answer": "x",
            "from": None if kind == "no" else t[0], "to": None if kind == "no" else t[1]}


def test_complete_questions_have_no_problems():
    qs = [_q("yes")] * 3 + [_q("no")] * 3 + [_q("when")] * 2 + [_q("what")] * 2
    assert question_problems({"data": {"r": qs}}) == []


def test_missing_questions_same_wording_and_wrong_times_are_reported():
    qs = [_q("yes")] * 2 + [_q("no")] * 3 + [_q("when", t=(20, 10))] + [_q("when")] + [_q("what")] + [_q("what", other="did I wash a  cup")]
    out = "\n".join(question_problems({"data": {"r": qs}}))
    assert "2 of 3 'yes'" in out and "no valid time" in out and "same words" in out and out.count("\n") == 2


def test_a_meal_labelled_twice_is_one_event(tmp_path):
    rows = {"A": "c156 0.00 8.40;c065 0.00 20.60;c106 5.00 9.00;c156 25.00 28.00", "B": "c065 0.00 5.00"}
    for name in ("train", "test"):
        with open(tmp_path / f"CharadesEgo_v1_{name}_only1st.csv", "w") as f:
            f.write("id,actions\n" + ("".join(f"{k},{v}\n" for k, v in rows.items()) if name == "test" else ""))
    parts = [Part("A", "", 0, 30, 0), Part("B", "", 0, 10, 30)]
    rec = Recording("r", "Charades-Ego", "p", "test", parts, parts, 40)
    ev = charades_events(rec, str(tmp_path))
    assert [(e.kind, e.start, e.end) for e in ev] == [("eat", 0, 20.6), ("drink", 5, 9), ("eat", 25, 28), ("eat", 30, 35)]
    assert event_id(rec, ev[0]) == "r/eat/0.0"


# ── checks on the files people send (TODO H1, H2) ──

from evaluation.human.kit import check_moments, check_questions, home_lengths


def _file(name, half, recs, start=0):
    """A correct writer's file: 10 questions per recording, every wording different."""
    data = {}
    for r in recs:
        qs = []
        for i, kind in enumerate(["yes"] * 3 + ["no"] * 3 + ["when"] * 2 + ["what"] * 2):
            n = f"{r} {start + i}"
            qs.append({"kind": kind, "question": f"Did I do thing {n}?", "other_words": f"Was thing {n} done by me?",
                       "answer": "Yes", "from": None if kind == "no" else 10.0, "to": None if kind == "no" else 20.0})
        data[r] = qs
    return {"task": "questions", "name": name, "half": half, "saved": "2026-12-18T10:00:00Z", "data": data}


def test_the_twenty_home_recordings_have_lengths():
    lengths = home_lengths()
    assert len(lengths) == 20 and list(lengths)[0] == "adl_P_01" and all(v > 60 for v in lengths.values())


def test_two_correct_question_files_pass():
    recs = list(home_lengths())
    problems, summary = check_questions([_file("Sneha", 1, recs[:10]), _file("Avinash", 2, recs[10:])])
    assert problems == [] and len(summary) == 2


def test_every_kind_of_mistake_in_the_question_files_is_named():
    recs = list(home_lengths())
    a, b = _file("Sneha", 1, recs[:10]), _file("Avinash", 2, recs[10:9:-1] + recs[12:])   # P_11 missing
    a["data"][recs[0]][0]["to"] = 1e6                                  # after the end of the recording
    a["data"][recs[0]][3]["from"] = 5.0                                # a "did not happen" question with a time
    a["data"][recs[0]][1]["question"] = a["data"][recs[0]][2]["question"]       # the same question twice in one recording
    a["data"][recs[2]][2]["other_words"] = "Was it done"               # no question mark
    b["data"][recs[0]] = b["data"].pop(recs[12])                       # a recording of the other half, written twice
    del a["data"][recs[3]][4]["answer"]                               # a missing field
    problems, _ = check_questions([a, b])
    text = "\n".join(problems)
    for expected in ("outside the recording", "has a time", "was already used", "does not end with '?'",
                     "missing answer", "is not in half 2", "written by both", f"{recs[12]}: nobody wrote"):
        assert expected in text, expected


def test_a_file_from_another_page_is_refused():
    problems, _ = check_questions([{"task": "moments", "answers": {}}], {"r": 100.0})
    assert "not a file saved by questions.html" in problems[0]


EVENTS = [{"id": f"rec/drink/{i}.0"} for i in range(6)]


def _judged(name, values):
    return {"task": "moments", "name": name, "saved": "x", "answers": {e["id"]: v for e, v in zip(EVENTS, values)}}


def test_two_complete_judgement_files_give_the_agreement():
    a = _judged("Sathwik", ["clear", "clear", "hint", "no", "no", "other"])
    b = _judged("Akshitha", ["clear", "hint", "hint", "no", "clear", "other"])
    problems, summary = check_moments([a, b], EVENTS)
    assert problems == []
    assert any("4 the same (66.7%)" in s for s in summary)
    assert any("3 of 6 visible" in s for s in summary)       # clear/clear, clear/hint, hint/hint; clear/no is not


def test_missing_unknown_and_wrong_judgements_are_named():
    a = _judged("Sathwik", ["clear"] * 5)                     # one moment not judged
    a["answers"]["rec/eat/9.0"] = "clear"                     # a moment that does not exist
    b = _judged("Akshitha", ["clear"] * 5 + ["maybe"])        # not an allowed answer
    problems, _ = check_moments([a, b], EVENTS)
    text = "\n".join(problems)
    assert "1 of 6 moments not judged" in text and "unknown moments" in text and "not one of clear" in text
    assert "two people" in "\n".join(check_moments([a], EVENTS)[0])
