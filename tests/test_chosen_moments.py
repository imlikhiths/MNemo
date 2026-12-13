# evaluation/chosen_moments.py: what the diary loses when only the chosen windows are described.
import numpy as np

from evaluation import chosen_moments as M
from evaluation.found import Found


class _Match:
    """A label set in which every line finds one drink, and a tenth of it by luck."""
    def found(self, use):
        n = int(np.sum(use))
        return {"drink": Found(n, n / 10, 20)}


class _Labels:
    def match(self, entry, rows):
        return _Match()


def test_every_way_is_counted_on_the_same_saved_answers(monkeypatch):
    class Rec:
        id = "s"
    diary = {"windows": [{"k": k} for k in range(20)]}
    monkeypatch.setattr(M, "load_recording", lambda e: Rec())
    monkeypatch.setattr(M, "lines", lambda d: [{"k": k} for k in range(20)])
    monkeypatch.setattr(M.W, "choose", lambda rec, ks, g, d: {k: k < 5 for k in ks})
    r = M.one({}, diary, ("drink", "eat"), _Labels(), None, {})
    assert r["described"] == {"every window": 20, "chosen": 5, "evenly spaced": 5}
    assert [r["found"][w].found for w in M.WAYS] == [20, 5, 5] and r["without"] == ["the action model"]
    assert r["alone"] == {"the action model": None, "the intake detector": 5}
    text = "\n".join(M.table("Homes", "drinking", [r, r]))
    assert "| **all** | 40 | 25% | **40/40 (4)** | **10/40 (1)** |" in text
    assert "36 with every window, 9 with the chosen ones (25% of it)" in text
    assert "chosen minus every window: -27" in text and "the intake detector alone (and a window every 20 s) describes 25%" in text
    assert "| s |" in text and "| s |" not in "\n".join(M.table("Homes", "drinking", [r], each=False))
