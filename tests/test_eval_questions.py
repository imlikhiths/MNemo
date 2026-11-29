# evaluation/truth.py + evaluation/questions.py: questions from annotations; expected answers under camera-off time.
from evaluation.questions import (Question, action_questions, clock_text, expected_answer, intake_questions, noun_text,
                               score)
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
    rec = _rec()
    qs = [q for q in intake_questions(rec, [_ev(600, 615, "medicine")]) if q.topic == "medicine"]
    texts = {q.family: (q.text, q.truth) for q in qs}
    assert texts["today"] == ("Did I take my medicine today?", "yes")
    assert texts["after"] == ("Did I take my medicine after 9:05?", "yes")             # 5 min before 9:10
    assert texts["after_neg"] == ("Did I take my medicine after 9:13?", "no")          # 2 min after 9:10:15, ceiled
    assert texts["last"] == ("When did I last take my medicine?", "yes")
    no = [q for q in intake_questions(rec, []) if q.topic == "eat"]
    assert [(q.family, q.truth) for q in no] == [("today", "no"), ("last", "no")]


def test_no_hard_negative_without_five_minutes_left():
    qs = intake_questions(_rec(dur=900.0), [_ev(700, 720, "drink")])
    assert not any(q.family == "after_neg" for q in qs if q.topic == "drink")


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


def test_action_questions_hard_negatives_are_plausible_and_absent():
    evs = [_ev(10, 12, verb="open", noun="fridge"), _ev(20, 22, verb="take", noun="milk"),
           _ev(30, 32, verb="close", noun="fridge"), _ev(40, 42, verb="pour", noun="milk")]
    plausible = {("open", "milk"), ("take", "fridge"), ("wash", "milk"), ("open", "fridge"), ("take", "milk")}
    qs = action_questions(_rec(dur=1200), evs, plausible)
    fam = {}
    for q in qs:
        fam.setdefault(q.family, []).append(q.text)
    assert set(fam["pair"]) == {"Did I open the fridge?", "Did I pick up the milk?", "Did I close the fridge?",
                                "Did I pour the milk?"}
    assert set(fam["other_obj"]) == {"Did I open the milk?", "Did I pick up the fridge?"}
    assert fam["other_verb"] == ["Did I wash the milk?"]
    assert all(q.truth == "no" for q in qs if q.family in ("other_obj", "other_verb", "wrong_time"))
    assert len(fam["wrong_time"]) == 4                                           # all pairs end > 5 min early


def test_place_clamps_an_event_cut_by_the_part_end():
    rec = Recording("s", "EPIC-KITCHENS-100", "p", "test", [Part("v", "f", 0, 100, 50)],
                    [Part("v", "f", 0, 100, 50)], 150)
    assert _place(rec, "v", 90, 130) == (140, 150) and _place(rec, "v", 120, 130) is None
