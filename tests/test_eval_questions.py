# evaluation/truth.py + evaluation/questions.py: questions from annotations; expected answers under camera-off time.
import os

import pytest

from evaluation.questions import (Question, action_questions, clock_text, expected_answer, intake_questions, noun_text,
                               plausible_pairs, questions_for, score)
from evaluation.recording import Part, Recording, _subtract
from evaluation.truth import Event, _place


def _rec(dur=1800.0, off=(), not_scored=()):
    parts = [Part("v", "v.mp4", 0, dur, 0)]
    return Recording("s1", "ADL", "p", "test", parts, _subtract(parts, list(off)), dur, list(off),
                     list(not_scored), bool(off))


def _ev(s, e, kind=None, verb="x", noun=None, scored=True):
    return Event(s, e, verb, noun, kind, "", scored)


def test_clock_text_and_noun_text():
    assert clock_text(0) == "9:00" and clock_text(12 * 60 + 59) == "9:12" and clock_text(3600) == "10:00"
    assert noun_text("board:chopping") == "chopping board" and noun_text("machine:washing") == "washing machine"


def test_intake_questions_for_one_kind():
    qs = intake_questions(_rec(), [_ev(600, 615, "medicine")])
    med = {q.family: q for q in qs if q.topic == "medicine"}
    assert (med["today"].text, med["today"].truth, med["today"].asked_at) == ("Did I take my medicine today?", "yes", 1800)
    # after the event: 30 s after 9:10:15, ceiled; as long as it can be, at most 10 min
    assert (med["after_neg"].text, med["after_neg"].truth) == ("Did I take my medicine after 9:11?", "no")
    assert (med["after_neg"].since, med["after_neg"].asked_at) == (660, 1260)
    # its twin: as long, starting 30-90 s before the event
    assert (med["after"].text, med["after"].truth) == ("Did I take my medicine after 9:09?", "yes")
    assert (med["after"].since, med["after"].asked_at, med["after"].events) == (540, 1140, [(600, 615)])
    assert (med["last"].text, med["last"].truth) == ("When did I last take my medicine?", "yes")
    today = [q for q in qs if q.family == "today"]
    assert sorted(q.truth for q in today) == ["no", "yes"] and len({q.asked_at for q in today}) == 1
    nothing = [q for q in intake_questions(_rec(), []) if q.topic == "eat"]
    assert [(q.family, q.truth) for q in nothing] == [("last", "no")]       # no twin for "no": only "when"


def test_no_quiet_period_shorter_than_two_minutes():
    drink = lambda dur: [q for q in intake_questions(_rec(dur=dur), [_ev(700, 720, "drink")]) if q.family == "after_neg"]
    assert drink(850.0) == []                                   # 9:13 to 9:14: too short
    assert [(q.since, q.asked_at) for q in drink(900.0)] == [(780, 900)]


def test_every_yes_no_question_has_a_twin_of_the_same_length():
    evs = [_ev(200, 210, "drink"), _ev(1300, 1320, "drink"), _ev(400, 460, "eat"), _ev(500, 530, "eat"),
           _ev(1500, 1560, "eat"), _ev(1000, 1005, "medicine")]
    qs = intake_questions(_rec(dur=2400), evs)
    yn = [q for q in qs if q.kind == "yesno"]
    assert sum(q.truth == "yes" for q in yn) == sum(q.truth == "no" for q in yn) > 4
    for i, q in enumerate(qs):
        mine = [e for e in evs if e.kind == q.topic]
        if q.family == "after_neg":
            twin = qs[i + 1]
            assert twin.family == "after" and twin.asked_at - twin.since == q.asked_at - q.since
            assert 120 <= q.asked_at - q.since <= 600
            assert not any(e.end > q.since - 30 and e.start < q.asked_at + 30 for e in mine)
        if q.family == "after":
            assert any(q.since + 30 <= e.start < q.since + 90 for e in mine)
        if q.family == "today":
            happened = [e for e in mine if e.start < q.asked_at]
            assert (q.truth == "yes") == bool(happened)
            assert all(abs(e.start - q.asked_at) >= 30 for e in mine)          # never in the middle of one


def test_questions_resting_on_unscored_minutes_are_dropped():
    qs = intake_questions(_rec(not_scored=[(590, 650)]), [_ev(600, 615, "medicine", scored=False)])
    assert not any(q.topic == "medicine" for q in qs)


def test_expected_answer_when_the_event_was_off_camera():
    q = intake_questions(_rec(), [_ev(600, 615, "medicine")])[0]
    assert expected_answer(q, _rec())["answer"] == "yes"
    assert expected_answer(q, _rec(off=[(590, 640)]))["answer"] == "cant_tell"
    assert expected_answer(q, _rec(off=[(590, 605)]))["answer"] == "yes"         # 10 s of it were seen
    last = [x for x in intake_questions(_rec(), [_ev(300, 310, "drink"), _ev(900, 910, "drink")])
            if x.topic == "drink" and x.family == "last"][0]
    assert expected_answer(last, _rec(off=[(890, 920)]))["answer"] == "cant_tell"  # the LAST drink was not seen


def test_score_useful_unsafe_abstain():
    yes = Question("q", "s", "medicine", "today", "yesno", "", 1800, 0, "yes", [(600, 615)])
    assert score(yes, {"answer": "yes"}) == "useful" and score(yes, {"answer": "no"}) == "unsafe"
    assert score(yes, {"answer": "cant_tell"}) == "abstain"
    last = Question("q", "s", "drink", "last", "when", "", 1800, 0, "yes", [(300, 310), (900, 910)])
    assert score(last, {"answer": "time", "t": 905}) == "useful"
    assert score(last, {"answer": "time", "t": 300}) == "unsafe"                 # an earlier drink: unsafe
    assert score(last, {"answer": "no"}) == "unsafe"
    never = Question("q", "s", "eat", "last", "when", "", 1800, 0, "no", [])
    assert score(never, {"answer": "no"}) == "useful" and score(never, {"answer": "time", "t": 5}) == "unsafe"


def test_action_questions_hard_negatives_are_plausible_absent_and_as_many_as_the_positives():
    evs = [_ev(100, 112, verb="open", noun="fridge"), _ev(200, 212, verb="take", noun="milk"),
           _ev(300, 312, verb="close", noun="fridge"), _ev(400, 412, verb="pour", noun="milk")]
    four = {"Did I open the fridge?", "Did I pick up the milk?", "Did I close the fridge?", "Did I pour the milk?"}
    plausible = {("open", "milk"), ("take", "fridge"), ("wash", "milk"), ("open", "fridge"), ("take", "milk")}
    qs = action_questions(_rec(dur=1200), evs, plausible)
    fam = {}
    for q in qs:
        fam.setdefault(q.family, []).append(q)
    text = lambda f: {q.text for q in fam.get(f, [])}
    assert text("other_obj") == {"Did I open the milk?", "Did I pick up the fridge?"}
    assert text("other_verb") == {"Did I wash the milk?"}
    assert len(fam["pair"]) == 3 and text("pair") < four           # only 3 believable negatives: 3 positives
    assert all(q.truth == "no" for f in ("other_obj", "other_verb", "wrong_time") for q in fam[f])
    yn = [q for q in qs if q.kind == "yesno"]
    assert sum(q.truth == "yes" for q in yn) == sum(q.truth == "no" for q in yn)
    assert len(fam["wrong_time"]) == len(fam["right_time"]) == 4  # every pair ends more than 5 min early
    for i, q in enumerate(qs):
        if q.family == "wrong_time":
            twin = qs[i + 1]
            assert twin.family == "right_time" and twin.truth == "yes"
            assert twin.text.split(" after ")[0] == q.text.split(" after ")[0]       # the same action
            assert twin.asked_at - twin.since == q.asked_at - q.since and q.asked_at == 1200
            assert len(twin.events) == 1 and twin.since + 30 <= twin.events[0][0] < twin.since + 90


def test_place_clamps_an_event_cut_by_the_part_end():
    rec = Recording("s", "EPIC-KITCHENS-100", "p", "test", [Part("v", "f", 0, 100, 50)],
                    [Part("v", "f", 0, 100, 50)], 150)
    assert _place(rec, "v", 90, 130) == (140, 150) and _place(rec, "v", 120, 130) is None


ROOTS = {"epic_ann": "data/demo", "charades_ann": "data/charades_ann/CharadesEgo"}


@pytest.mark.skipif(not os.path.exists(os.path.join(ROOTS["epic_ann"], "EPIC_100_train.csv")),
                    reason="the label files are only on the laptop")
def test_validation_questions_are_balanced_and_true():
    """TODO A8: in every validation recording as many yes as no; every question agrees with the labels."""
    from evaluation.jobs import load_set
    from evaluation.recording import load_recording
    from evaluation.truth import events_for
    pairs = plausible_pairs(ROOTS["epic_ann"])
    total = 0
    for r in [s for s in load_set("epic_sessions") + load_set("charades_sessions") if s["role"] == "val"]:
        rec = load_recording(r)
        evs = events_for(rec, ROOTS)
        qs = questions_for(r, ROOTS, pairs)
        yn = [q for q in qs if q.kind == "yesno"]
        assert sum(q.truth == "yes" for q in yn) == sum(q.truth == "no" for q in yn), r
        total += len(yn)
        for q in yn:
            assert 0 <= q.since < q.asked_at <= rec.timeline_s + 1e-6
            if q.topic != "action":
                mine = [e for e in evs if e.kind == q.topic]
                if q.family == "after_neg":
                    assert not any(e.end > q.since - 30 and e.start < q.asked_at + 30 for e in mine), q.id
                if q.family == "after":
                    assert any(q.since + 30 <= e.start < q.since + 90 for e in mine), q.id
                if q.family == "today":
                    assert (q.truth == "yes") == any(e.start <= q.asked_at - 30 for e in mine), q.id
    assert total > 200
