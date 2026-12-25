# Tests for evaluation/human/judge_rows.py (TODO H3 / SE5)
import json

import pytest

from evaluation.human.judge_rows import (
    LABELS, SYSTEMS, build_sheet, collect_candidates, format_row, is_t1_or_t3, merge, sample_and_hide,
)


def _diary(rows, chosen_ks=(0,)):
    windows = [{"k": k, "t": k * 4.0, "called": True} for k in range(len(rows))]
    return {"windows": windows, "rows": rows, "stats": {"video_seconds": len(rows) * 4.0}}


def _row(k, verb="opens", obj="fridge", where="kitchen", place="kitchen"):
    return {"verb": verb, "object": obj, "where": where, "place": place, "t": k * 4.0, "t_end": (k + 1) * 4.0}


def test_format_row_and_set_filter():
    assert format_row(_row(0)) == "opens fridge (kitchen)"
    assert format_row(_row(0, where="-", place="sink")) == "opens fridge [sink]"
    assert is_t1_or_t3({"dataset": "ADL", "id": "adl_P_01"}) is True
    assert is_t1_or_t3({"dataset": "EPIC-KITCHENS-100", "video": "P02_01"}) is True
    assert is_t1_or_t3({"dataset": "EPIC-KITCHENS-100", "parts": []}) is False
    assert is_t1_or_t3({"dataset": "Charades-Ego", "parts": []}) is False


def test_sheet_samples_equally_hides_system_and_is_reproducible(tmp_path):
    diaries = tmp_path / "runs"
    for sys_name in ("states", "captions"):
        d = diaries / "diaries" / sys_name
        d.mkdir(parents=True)
        rows = [_row(k, verb="cuts", obj=f"item{k}") for k in range(6)]
        (d / "epic_P02_01_0__nogap.json").write_text(json.dumps(_diary(rows)))
        (d / "adl_P_01__nogap.json").write_text(json.dumps(_diary(rows)))
    jobs = [
        {"system": "states", "model": "Qwen/Qwen3-VL-4B-Instruct", "frames": 8,
         "rec": {"id": "epic_clip", "dataset": "EPIC-KITCHENS-100", "video": "P02_01", "start": 0, "end": 60}},
        {"system": "captions", "model": "Qwen/Qwen3-VL-4B-Instruct", "frames": 8,
         "rec": {"id": "epic_clip", "dataset": "EPIC-KITCHENS-100", "video": "P02_01", "start": 0, "end": 60}},
    ]
    # Make id match rec_id format used by evaluation.jobs
    from evaluation.jobs import rec_id
    rid = rec_id(jobs[0]["rec"])
    for sys_name in ("states", "captions"):
        src = diaries / "diaries" / sys_name / "epic_P02_01_0__nogap.json"
        src.rename(diaries / "diaries" / sys_name / f"{rid}__nogap.json")
    jobs_file = tmp_path / "jobs.json"
    jobs_file.write_text(json.dumps({"jobs": jobs}))
    chosen_file = tmp_path / "chosen.json"
    chosen_file.write_text(json.dumps({"jobs": [{"rec": jobs[0]["rec"], "gaps": False, "chosen": [0, 1, 2, 3]}]}))
    out_dir = tmp_path / "sheet"
    key_file = tmp_path / "key.json"
    n = build_sheet([str(diaries)], str(jobs_file), str(chosen_file), str(out_dir), str(key_file),
                    per_system=3, seed=0, skip_clips=True)
    assert n == 9
    items_js = (out_dir / "items.js").read_text()
    for sys_name in SYSTEMS:
        assert sys_name not in items_js
    assert (out_dir / "rows.html").exists()
    key = json.loads(key_file.read_text())
    assert len(key) == 9
    assert {v["system"] for v in key.values()} == set(SYSTEMS)
    # Deterministic with same seed
    key_file2 = tmp_path / "key2.json"
    build_sheet([str(diaries)], str(jobs_file), str(chosen_file), str(tmp_path / "sheet2"), str(key_file2),
                per_system=3, seed=0, skip_clips=True)
    assert json.loads(key_file2.read_text()) == key


def test_sample_raises_when_too_few_candidates():
    cands = {"engram-chosen": [], "states": [], "captions": []}
    with pytest.raises(ValueError):
        sample_and_hide(cands, per_system=1)


def test_merge_kappa_and_tiebreak():
    key = {
        "a": {"system": "engram-chosen"},
        "b": {"system": "states"},
        "c": {"system": "captions"},
        "d": {"system": "engram-chosen"},
    }
    f1 = {"task": "rows", "name": "A", "answers": {"a": "correct", "b": "invented", "c": "near_miss", "d": "unannotated"}}
    f2 = {"task": "rows", "name": "B", "answers": {"a": "correct", "b": "invented", "c": "invented", "d": "unannotated"}}
    out, probs, summary = merge([f1, f2], key)
    assert probs == []
    assert out["disagreements"] == ["c"]
    assert out["labels"]["c"] == "disputed"
    assert out["kappa"] == pytest.approx(0.667, abs=0.01)
    assert any("Cohen's kappa" in s for s in summary)

    tb = {"task": "rows", "name": "C", "answers": {"c": "near_miss"}}
    out2, probs2, _ = merge([f1, f2], key, tiebreak=tb)
    assert probs2 == []
    assert out2["labels"]["c"] == "near_miss"
    assert out2["tiebreak"] == "C"

    # Missing tiebreak entry fails
    _, probs3, _ = merge([f1, f2], key, tiebreak={"task": "rows", "name": "C", "answers": {}})
    assert any("missing from tiebreak" in p for p in probs3)


def test_merge_rejects_bad_files():
    key = {"a": {"system": "states"}}
    _, probs, _ = merge([{"task": "moments", "name": "A", "answers": {}}], key)
    assert any("two people" in p for p in probs)
    _, probs2, _ = merge(
        [{"task": "rows", "name": "A", "answers": {"a": "maybe"}},
         {"task": "rows", "name": "B", "answers": {}}], key,
    )
    text = "\n".join(probs2)
    assert "not allowed words" in text and "not judged" in text
