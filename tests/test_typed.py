# The questions people write (evaluation/typed.py, amendment A3): how they are read, asked and scored.

import json

import pytest

from evaluation import final_analysis as F
from evaluation import typed as T
from evaluation.jobs import load_set
from evaluation.recording import load_recording


@pytest.fixture
def home():
    entry = next(s for s in load_set("adl_sessions") if s["role"] == "test")
    return entry, load_recording(entry)


def people(rec_id):
    qs = [("yes", "Did I drink anything after 9:10?", "Have I had a drink since 9:10?", "Yes", 700.0, 710.0),
          ("no", "Did I water the plants?", "Have I watered the plants?", "No", None, None),
          ("when", "When did I last eat something?", "What time did I last eat?", "09:20", 1200.0, 1230.0),
          ("what", "Where did I leave my phone?", "Where is my phone?", "On the table", 50.0, 55.0),
          ("no", "Did I take my tablets?", "Have I had my medicine?", "No", None, None)]
    return {rec_id: [{"id": f"{rec_id}/people/{i}", "kind": k, "question": q, "other_words": o, "answer": a, "from": f,
                      "to": t} for i, (k, q, o, a, f, t) in enumerate(qs)]}


def test_the_writers_answer_becomes_the_truth(home):
    entry, rec = home
    qs = people(entry["id"])[entry["id"]]
    yes, no, when, what, pills = (T.truth(q, rec) for q in qs)
    assert (yes.kind, yes.truth, yes.events) == ("yesno", "yes", [(700.0, 710.0)])
    assert (no.kind, no.truth, no.events) == ("yesno", "no", [])
    assert (when.kind, when.events, when.asked_at, when.since) == ("when", [(1200.0, 1230.0)], rec.timeline_s, 0.0)
    assert what.kind == "what" and yes.topic == "people" and pills.topic == "medicine"


def test_the_kind_and_period_are_read_from_the_words_as_mnemo_reads_them(home):
    _, rec = home
    kind, q = T.read_question("x", "Did I drink anything after 9:10?", rec)
    assert kind == "yesno" and q.since == 600.0 and q.asked_at == rec.timeline_s
    kind, q = T.read_question("x", "When did I last eat something?", rec)
    assert kind == "when" and q.since == 0.0
    assert T.read_question("x", "How many times did I open the fridge?", rec)[0] == "count"
    assert T.read_question("x", "Where did I leave my phone?", rec)[1].kind == "what"
    kind, q = T.read_question("x", "Did I drink anything yesterday?", rec)       # nothing of it was filmed
    assert q.since == q.asked_at


def test_mnemos_words_become_a_verdict():
    assert T.verdict_of({"verdict": "time", "answer": "At 09:12:30. You drank water."}) == \
        {"answer": "time", "t": 750.0, "parsed": True}
    assert T.verdict_of({"verdict": "cant_tell", "answer": "I can't tell"}) == {"answer": "cant_tell", "parsed": True}
    assert T.verdict_of({"answer": "On the table.", "mode": "free"}) == {"answer": "free", "parsed": True}


def test_the_job_file_holds_the_wordings_but_never_the_answers(home):
    entry, _ = home
    jobs = T.make_jobs(people(entry["id"]))
    q = jobs[0]["questions"][0]
    assert set(q) == {"id", "text", "other_words"} and jobs[0]["typed"] and not jobs[0]["gaps"]
    with pytest.raises(ValueError, match="not test home recordings"):
        T.make_jobs({"charades_XXXX": []})


def answers_file(tmp_path, system, entry, answers):
    f = tmp_path / "answers" / system
    f.mkdir(parents=True, exist_ok=True)
    (f / f"{entry['id']}__nogap.json").write_text(json.dumps({"answers": answers}))


def test_scoring_people_questions(home, tmp_path):
    entry, _ = home
    ppl = people(entry["id"])
    jobs = T.make_jobs(ppl)
    ids = [q["id"] for q in ppl[entry["id"]]]
    answers_file(tmp_path, "engram", entry, [
        {"id": ids[0], "wording": 0, "answer": "yes", "parsed": True}, {"id": ids[0], "wording": 1, "answer": "no", "parsed": True},
        {"id": ids[1], "wording": 0, "answer": "yes", "parsed": True},
        {"id": ids[2], "wording": 0, "answer": "time", "t": 1240.0, "parsed": True},
        {"id": ids[3], "wording": 0, "answer": "free", "parsed": True},
        {"id": ids[4], "wording": 0, "answer": "free", "parsed": True}])
    with_judgement = {"engram": {f"{ids[4]}/0": "abstain"}}
    v, truth, waiting = F.load_typed([str(tmp_path)], jobs, ppl, ["engram"], with_judgement)
    e = v[("engram-cov", False)]
    assert e[ids[0]]["verdict"] == "useful" and e[ids[0]]["second"] == "unsafe"
    assert e[ids[1]]["verdict"] == "unsafe"                       # a "yes" when it did not happen
    assert e[ids[2]]["verdict"] == "useful"                       # 1240 s lies within 30 s of 1200 to 1230 s
    assert ids[3] not in e                                        # where / what: people judge it, not part of PE3
    assert e[ids[4]]["verdict"] == "abstain" and waiting == []
    _, _, waiting = F.load_typed([str(tmp_path)], jobs, ppl, ["engram"], {})
    assert waiting == [f"engram {ids[4]}"]                        # an answer in words to a yes/no question needs people


def test_a_missing_answer_to_a_people_question_stops_the_analysis(home, tmp_path):
    entry, _ = home
    ppl = people(entry["id"])
    answers_file(tmp_path, "direct", entry, [])
    with pytest.raises(ValueError, match="answers to people's questions are missing"):
        F.load_typed([str(tmp_path)], T.make_jobs(ppl), ppl, ["direct"], {})


def test_the_runner_asks_typed_questions_without_a_gpu(home):
    from evaluation.run_answers import FakeModel, answer_typed
    entry, rec = home
    job = T.make_jobs(people(entry["id"]))[0]
    rows = [{"t": 700.0, "t_end": 704.0, "ts_start": T.at(700.0), "ts_end": T.at(704.0), "verb": "drinks",
             "object": "water", "where": "-", "place": "kitchen"}]                # as evaluation.diary_runner.diary_rows
    out, chars = answer_typed("llovi", job, rec, rows, FakeModel(), None)
    assert [a["kind"] for a in out] == ["yesno", "yesno", "when", "what", "yesno"] and chars == 40_000
    assert out[0]["since"] == 600.0 and out[3]["answer"] == "free"
    mnemo, _ = answer_typed("engram", job, rec, rows, FakeModel(), None)
    assert len(mnemo) == 10 and {a["wording"] for a in mnemo} == {0, 1}
