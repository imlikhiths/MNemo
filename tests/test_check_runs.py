# tools/check_runs.py: a run is complete only when every job has one readable output; differing copies stop it.
import json

from evaluation import freeze
from tools.check_runs import check, wanted

SPEC = {"systems": ["engram", "direct"], "jobs": [{"rec": {"id": "r1"}, "gaps": False}, {"rec": {"id": "r1"}, "gaps": True}]}


def put(root, rel, content):
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(content))


def test_every_system_and_camera_condition_is_wanted():
    assert wanted("answers", SPEC) == ["answers/direct/r1__gaps.json", "answers/direct/r1__nogap.json",
                                       "answers/engram/r1__gaps.json", "answers/engram/r1__nogap.json"]
    diaries = {"jobs": [{"rec": {"id": "r1"}, "gaps": False, "system": "states"}]}
    assert wanted("diaries", diaries) == ["diaries/states/r1__nogap.json"]


def test_missing_differing_and_broken_outputs_are_named(tmp_path):
    a, b = tmp_path / "account0", tmp_path / "account1"
    good = {"job": {}, "answers": [{"id": "q", "answer": "yes"}]}
    put(a, "answers/engram/r1__nogap.json", good)
    put(b, "answers/engram/r1__nogap.json", good)                      # the same copy twice is fine
    put(a, "answers/engram/r1__gaps.json", good)
    put(b, "answers/engram/r1__gaps.json", {"job": {}, "answers": [{"id": "q", "answer": "no"}]})   # differs
    (a / "answers/direct").mkdir(parents=True)
    (a / "answers/direct/r1__nogap.json").write_text("{cut off")       # a broken download
    missing, bad, found = check("answers", SPEC, [str(a), str(b)])
    assert found == ["answers/engram/r1__nogap.json"]
    assert missing == ["answers/direct/r1__gaps.json"]
    assert any("copies that differ" in x for x in bad) and any("cannot be read" in x for x in bad)


def test_a_job_file_fingerprint_ignores_the_chosen_windows(tmp_path):
    p = tmp_path / "jobs.json"
    p.write_text(json.dumps({"jobs": [{"rec": {"id": "r"}, "questions": [1]}]}))
    before = freeze.jobs_sha(str(p))
    p.write_text(json.dumps({"jobs": [{"rec": {"id": "r"}, "questions": [1], "chosen": [3, 4]}]}))
    assert freeze.jobs_sha(str(p)) == before
    p.write_text(json.dumps({"jobs": [{"rec": {"id": "r"}, "questions": [2]}]}))
    assert freeze.jobs_sha(str(p)) != before
    assert freeze.jobs_sha(str(tmp_path / "none.json")) is None
