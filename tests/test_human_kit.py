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
