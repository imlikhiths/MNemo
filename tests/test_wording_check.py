# evaluation/wording_check.py: agreement of the two wordings, as said and as Mnemo reads it (A0.15).
from evaluation.questions import Question
from evaluation.wording_check import agreement, kind_of
from query.coverage_qa import diary_verdict


def _q(truth="no"):
    return Question("q", "s", "drink", "after", "yesno", "Did I drink anything after 9:10?", 1600, 600, truth, [])


def test_cant_tell_against_no_agrees_only_as_mnemo_reads_it():
    pairs = [(_q(), {"answer": "no", "parsed": True}, {"answer": "cant_tell", "parsed": True}),
             (_q(), {"answer": "yes", "parsed": True}, {"answer": "no", "parsed": True})]
    assert agreement(pairs) == (0, 2)
    assert agreement(pairs, diary_verdict) == (1, 2)                                 # the yes / no flip stays
    assert kind_of(_q(), {"answer": "yes"}, {"answer": "no"}) == "no / yes"
