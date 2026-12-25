# Tests for evaluation/other_people.py (SE9)
import json

from evaluation.jobs import rec_id
from evaluation.other_people import measure, mentions_other_person, report


def test_mentions_other_person_matches_whole_words_only():
    assert mentions_other_person({"verb": "talks to", "object": "person", "where": "-", "place": "kitchen"}) is True
    assert mentions_other_person({"verb": "hands", "object": "cup", "where": "woman", "place": "room"}) is True
    assert mentions_other_person({"verb": "waves to", "object": "another person", "where": "-", "place": "hall"}) is True
    # Substring false positives must not fire ("he" in "kitchen", "her" in "other", "men" in "moment", "son" in "person")
    assert mentions_other_person({"verb": "opens", "object": "kitchen door", "where": "shelf", "place": "kitchen"}) is False
    assert mentions_other_person({"verb": "picks up", "object": "other cup", "where": "counter", "place": "home"}) is False
    assert mentions_other_person({"verb": "cleans", "object": "helmet", "where": "table", "place": "bedroom"}) is False


def test_measure_and_report_with_chosen(tmp_path):
    rec = {"id": "c1", "dataset": "Charades-Ego", "parts": []}
    rid = rec_id(rec)
    for sys_name, rows in (
        ("states", [
            {"t": 0.0, "verb": "opens", "object": "fridge"},
            {"t": 4.0, "verb": "talks to", "object": "friend"},
        ]),
        ("captions", [
            {"t": 0.0, "verb": "watches", "object": "tv"},
        ]),
    ):
        d = tmp_path / "diaries" / sys_name
        d.mkdir(parents=True)
        payload = {"windows": [{"k": 0, "t": 0.0, "called": True}, {"k": 1, "t": 4.0, "called": True}], "rows": rows}
        (d / f"{rid}__nogap.json").write_text(json.dumps(payload))
    jobs = [
        {"system": "states", "model": "Qwen/Qwen3-VL-4B-Instruct", "frames": 8, "rec": rec},
        {"system": "captions", "model": "Qwen/Qwen3-VL-4B-Instruct", "frames": 8, "rec": rec},
    ]
    m = measure([str(tmp_path)], jobs, {rid: {1}})
    assert m[("homes (Charades-Ego)", "states")]["other"] == 1
    assert m[("homes (Charades-Ego)", "states")]["rows"] == 2
    assert m[("homes (Charades-Ego)", "engram-chosen")]["other"] == 1
    assert m[("homes (Charades-Ego)", "engram-chosen")]["rows"] == 1
    assert m[("homes (Charades-Ego)", "captions")]["other"] == 0
    md = report(m)
    assert "engram-chosen" in md and "100.00%" in md and "50.00%" in md
