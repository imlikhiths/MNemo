# evaluation/run_answers.py, evaluation/qa_baselines.py: every answering system gets the same questions.
from datetime import timedelta

import numpy as np

from evaluation.qa_baselines import Shots, llovi_prompt
from evaluation.questions import Question
from evaluation.recording import CLOCK0
from evaluation.run_answers import FakeModel, answer_text


def _q(text="Did I drink anything today?", other="Have I had anything to drink today?"):
    return Question("s/drink/today/0", "s", "drink", "today", "yesno", text, 1800.0, 0.0, "", [], other)


def _row(t, verb="drinks", obj="water"):
    return {"t": t, "t_end": t + 4, "ts_start": CLOCK0 + timedelta(seconds=t), "ts_end": CLOCK0 + timedelta(seconds=t + 4),
            "verb": verb, "object": obj, "where": None, "place": "kitchen"}


def test_a_long_log_keeps_its_most_recent_lines():
    rows = [_row(t) for t in range(0, 1800, 4)]
    prompt, n = llovi_prompt(_q(), rows, max_chars=2000)
    assert 0 < n < len(rows)
    assert "09:29:56" in prompt and "09:00:00-" not in prompt                  # the last line is in, the first is not
    assert llovi_prompt(_q(), rows)[1] == len(rows)                          # half an hour fits easily


def test_mnemo_is_asked_both_wordings_the_others_one():
    m = FakeModel()
    a = answer_text("engram", [_q()], [_row(100)], m, None, 4)
    assert [x["wording"] for x in a] == [0, 1] and "Have I had anything to drink today?" in m.prompts[1]
    assert len(answer_text("llovi", [_q()], [_row(100)], m, None, 4)) == 1
    assert len(answer_text("engram", [_q(other="")], [_row(100)], m, None, 4)) == 1


def test_pictures_are_spread_over_the_asked_period():
    import cv2
    shots = Shots.__new__(Shots)
    shots.items = [(t / 2, cv2.imencode(".jpg", np.full((8, 8, 3), t % 255, np.uint8))[1]) for t in range(200)]
    got = shots.between(10.0, 60.0, 5)
    assert [t for t, _ in got] == [10.0, 22.5, 35.0, 47.0, 59.5]
    assert len(shots.between(10.0, 12.0, 96)) == 4 and shots.between(500, 600, 5) == []


def test_the_job_file_holds_no_truth():
    import json
    with open("evaluation/jobs/val-answers.json") as f:
        jobs = json.load(f)["jobs"]
    assert {k for j in jobs for q in j["questions"] for k in q} == {"id", "rec", "topic", "family", "kind", "text",
                                                                     "other_words", "asked_at", "since"}
    assert {j["gaps"] for j in jobs} == {False, True}
