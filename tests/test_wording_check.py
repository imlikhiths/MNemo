# evaluation/wording_check.py: agreement of the two wordings, as said and as Mnemo answers (A0.15, A0.17).
from evaluation.questions import Question
from evaluation.wording_check import agreement, as_mnemo, kind_of


class Filmed:
    def off_intervals(self):
        return []


def _q(topic="drink"):
    return Question("q", "s", topic, "after", "yesno", "Did I drink anything after 9:10?", 1600, 600, "no", [])


def _a(x):
    return {"answer": x, "parsed": True}


def test_cant_tell_against_no_agrees_only_as_mnemo_answers():
    pairs = [(_q(), _a("no"), _a("cant_tell"), Filmed()), (_q(), _a("yes"), _a("no"), Filmed())]
    assert agreement(pairs) == (0, 2)
    assert agreement(pairs, as_mnemo) == (1, 2)                                      # the yes / no flip stays
    assert kind_of(_q(), {"answer": "yes"}, {"answer": "no"}) == "no / yes"


def test_medicine_no_and_cant_tell_are_both_cant_tell():
    assert as_mnemo(_q("medicine"), _a("no"), Filmed())["answer"] == "cant_tell"       # A0.17
    assert agreement([(_q("medicine"), _a("no"), _a("cant_tell"), Filmed())], as_mnemo) == (1, 1)
