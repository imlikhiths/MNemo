# Tests for evaluation/retrieval.py (SE4)
import json

import numpy as np

from evaluation.jobs import rec_id
from evaluation.retrieval import evaluate, hits_event, recall_at_k, report


class _FakeEmbedder:
    """Toy embedder mapping 'beverage' and 'drink' to the same vector."""

    def embed(self, texts):
        out = []
        for t in texts:
            tl = t.lower()
            v = [1.0, 0.0] if any(w in tl for w in ("drink", "beverage", "water", "glass")) else [0.0, 1.0]
            out.append(v)
        return np.asarray(out, dtype=np.float32)


def test_hits_event_and_recall_at_k():
    row = {"t": 10.0, "t_end": 14.0}
    assert hits_event(row, [(15.5, 18.0)], tol_s=2.0) is True
    assert hits_event(row, [(20.0, 25.0)], tol_s=2.0) is False
    ranked = [{"t": 0.0, "t_end": 4.0}, {"t": 12.0, "t_end": 16.0}]
    assert recall_at_k(ranked, [(13.0, 15.0)], ks=(1, 2, 5)) == {1: 0, 2: 1, 5: 1}


def test_evaluate_keyword_vs_hybrid_with_chosen(tmp_path):
    rec = {"id": "c1", "dataset": "Charades-Ego", "parts": []}
    rid = rec_id(rec)
    rows = [
        {"t": 0.0, "t_end": 4.0, "verb": "opens", "object": "door"},
        {"t": 8.0, "t_end": 12.0, "verb": "sips", "object": "beverage"},
    ]
    for sys_name in ("states", "captions"):
        d = tmp_path / "diaries" / sys_name
        d.mkdir(parents=True)
        payload = {"windows": [{"k": 0, "t": 0.0, "called": True}, {"k": 2, "t": 8.0, "called": True}], "rows": rows}
        (d / f"{rid}__nogap.json").write_text(json.dumps(payload))
    jobs = [{
        "rec": rec,
        "gaps": False,
        "chosen": [2],
        "questions": [{"text": "Did I drink water?", "truth": "yes", "events": [(8.0, 12.0)], "since": 0.0, "asked_at": 20.0}],
    }]
    res = evaluate([str(tmp_path)], jobs, text_embedder=_FakeEmbedder(), ks=(1, 5))
    # Keyword cannot match "sips beverage" to "drink water"; hybrid does via _FakeEmbedder
    assert res[("homes (Charades-Ego)", "states", "keyword")]["hits"][1] == 0
    assert res[("homes (Charades-Ego)", "states", "hybrid")]["hits"][1] == 1
    assert res[("homes (Charades-Ego)", "engram-chosen", "hybrid")]["hits"][1] == 1
    md = report(res, ks=(1, 5))
    assert "R@1" in md and "engram-chosen" in md and "hybrid" in md
