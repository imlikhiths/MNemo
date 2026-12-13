# evaluation/jobs/test.json and test-answers.json: what the final test runs (docs/evaluation_plan.md, A1).
import json
from collections import Counter

from evaluation.jobs import ASK, rec_id, test_jobs, test_recordings


def _load(name):
    with open(f"evaluation/jobs/{name}.json") as f:
        return json.load(f)


def test_the_list_of_diaries_is_what_the_code_makes_and_holds_only_test_recordings():
    jobs = _load("test")["jobs"]
    assert jobs == json.loads(json.dumps(test_jobs()))
    assert all(j["rec"]["role"] == "test" and not j["gaps"] for j in jobs)
    assert Counter(j["system"] for j in jobs) == {"states": 155, "captions": 155, "states-check": 8, "states-neutral": 8,
                                                  "states-4-frames": 100, "states-2b": 100}
    assert {t: len(r) for t, r in test_recordings().items()} == {"T1": 100, "T2": 8, "T3": 20, "T4": 27}


def test_the_questions_hold_no_answers_and_every_recording_gets_its_diaries():
    d, spec = _load("test")["jobs"], _load("test-answers")
    made = {(rec_id(j["rec"]), j["system"]) for j in d}
    assert spec["systems"] == ["engram", "engram-chosen", "llovi", "direct"]
    for j in spec["jobs"]:
        assert j["rec"]["role"] == "test" and all(set(q) == set(ASK) for q in j["questions"])
        assert {(rec_id(j["rec"]), s) for s in ("states", "captions")} <= made
    assert Counter(rec_id(j["rec"]) for j in spec["jobs"]).most_common(1)[0][1] == 2             # with and without gaps
    ids = [q["id"] for j in spec["jobs"] if not j["gaps"] for q in j["questions"]]
    assert len(ids) == len(set(ids)) == 827


def test_the_freeze_sees_a_changed_question_but_not_the_chosen_windows(tmp_path, monkeypatch):
    from evaluation import freeze
    spec, before = _load("test-answers"), freeze.questions_sha()
    (tmp_path / "evaluation" / "jobs").mkdir(parents=True)
    path = tmp_path / "evaluation" / "jobs" / "test-answers.json"
    monkeypatch.setattr(freeze.C, "ROOT", str(tmp_path))
    spec["jobs"][0]["chosen"] = [1, 2]
    path.write_text(json.dumps(spec))
    assert freeze.questions_sha() == before
    spec["jobs"][0]["questions"][0]["asked_at"] += 1
    path.write_text(json.dumps(spec))
    assert freeze.questions_sha() != before
