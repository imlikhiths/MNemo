# evaluation/choose_windows.py: every rule keeps a part of the same answers, with the same number of descriptions.
import numpy as np

from evaluation.choose_windows import Described, best, curve, lines, report
from evaluation.found import Matches


def recording(name, good, n=30):
    """n windows with one diary line each. The lines of the windows in `good` find one labelled moment each."""
    hits = np.zeros((10, len(good), n), bool)
    for e, k in enumerate(good):
        hits[0, e, k] = True
    score = {k: 0.9 if k in good else 0.1 for k in range(n)}
    flat = dict.fromkeys(range(n), 0.0)
    return Described(name, list(range(n)), np.arange(n), Matches({"actions": hits}),
                     {"our model": score, "picture change": flat})


def test_same_number_of_windows_for_every_rule_and_a_good_model_wins():
    recs = [recording(f"r{i}", [3 + i, 12, 21]) for i in range(8)]
    points = curve(recs)
    p = best(points)
    assert 0.1 < p["threshold"] <= 0.9
    ours, even = (sum(f for f, _ in p["found"][n]) for n in ("our model", "evenly spaced"))
    assert ours == 24 and even < ours and p["gain_over_even"]["low"] > 0
    assert p["share"] < 0.5                                                    # the heartbeat adds a few windows
    assert "no simple rule found clearly more" in report(points, (24, 0))


def test_the_report_says_when_a_simple_rule_is_better():
    recs = [recording(f"r{i}", [3 + i, 12, 21]) for i in range(8)]
    for d in recs:
        d.signal["picture change"] = d.signal["our model"]                     # the rule knows, our model does not
        d.signal["our model"] = {k: float(k % 5 == 4) for k in d.ks}
    assert "does **not** choose better moments" in report(curve(recs), (24, 0))


def test_a_tie_goes_to_fewer_descriptions():
    g = lambda x: {"gain": x}
    points = [{"gain_over_even": g(2.0), "calls": 50}, {"gain_over_even": g(2.0), "calls": 30},
              {"gain_over_even": g(1.0), "calls": 10}]
    assert best(points)["calls"] == 30


def test_lines_know_their_window():
    w = {"k": 7, "t": 28.0, "seconds": 4.0, "called": True, "text": "PLACE: kitchen\nDID: opens | fridge | -\nDID: takes | milk | -"}
    out = lines({"windows": [w, dict(w, k=8, called=False)]})
    assert [(r["k"], r["verb"], r["object"], r["t_end"]) for r in out] == [(7, "opens", "fridge", 32.0), (7, "takes", "milk", 32.0)]
