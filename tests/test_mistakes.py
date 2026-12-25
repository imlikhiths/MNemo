# Tests for evaluation/mistakes.py (S4)
import json

from evaluation.jobs import rec_id
from evaluation.mistakes import analyze_recordings, report


class _FakeVocab:
    verb_key = {1: "open", 2: "close"}
    noun_key = {10: "fridge"}

    def verb_class(self, text):
        return 1 if text and "open" in text else 2 if text and "close" in text else None

    def noun_classes(self, text):
        return {10} if text and "fridge" in text else set()


class _FakeLabels:
    vocab = _FakeVocab()

    def moments(self, entry):
        if entry["dataset"] == "EPIC-KITCHENS-100":
            return [
                (0.0, 4.0, {"verb_class": 1, "nouns": {10}, "noun": "fridge"}),
                (8.0, 12.0, {"verb_class": 2, "nouns": {10}, "noun": "fridge"}),
            ]
        return [(4.0, 8.0, "drink"), (12.0, 16.0, "medicine")]


def test_analyze_recordings_counts_hits_and_misses(tmp_path):
    epic_rec = {"id": "e1", "dataset": "EPIC-KITCHENS-100", "video": "P04_01", "start": 0, "length": 20}
    ch_rec = {"id": "c1", "dataset": "Charades-Ego", "parts": []}
    for rec, rows in (
        (epic_rec, [{"t": 0.0, "t_end": 4.0, "verb": "opens", "object": "fridge", "source": "vlm"}]),
        (ch_rec, [{"t": 4.0, "t_end": 8.0, "verb": "drinks", "object": "water", "source": "vlm"}]),
    ):
        rid = rec_id(rec)
        d = tmp_path / "diaries" / "states"
        d.mkdir(parents=True, exist_ok=True)
        payload = {
            "job": {"style": "states"},
            "windows": [{"k": 0, "t": 0.0, "ts": "2026-11-02T09:00:00", "seconds": 4.0, "called": True,
                         "text": "DID: opens | fridge | -"},
                        {"k": 1, "t": 4.0, "ts": "2026-11-02T09:00:04", "seconds": 4.0, "called": True,
                         "text": "DID: drinks | water | -"}],
            "rows": rows,
        }
        (d / f"{rid}__nogap.json").write_text(json.dumps(payload))
    jobs = [
        {"system": "states", "model": "Qwen/Qwen3-VL-4B-Instruct", "frames": 8, "rec": epic_rec},
        {"system": "states", "model": "Qwen/Qwen3-VL-4B-Instruct", "frames": 8, "rec": ch_rec},
    ]
    data = analyze_recordings([str(tmp_path)], jobs, _FakeLabels(), {rec_id(epic_rec): {0}})
    assert data["states"]["verbs"]["open"] == [1, 1]
    assert data["states"]["verbs"]["close"] == [0, 1]
    assert data["states"]["intake"]["drink"] == [1, 1]
    assert data["states"]["intake"]["medicine"] == [0, 1]
    assert data["engram-chosen"]["verbs"]["open"] == [1, 1]
    md = report(data)
    assert "close fridge" in md and "medicine" in md and "Typical mistakes breakdown" in md
