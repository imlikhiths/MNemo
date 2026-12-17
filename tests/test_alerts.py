# "Left open" alerts (evaluation/alerts.py, amendment A4) on made-up moments whose answers are known.

from evaluation import alerts as A


def stream(spec):
    """spec: (start, end, truly open, believed open) per run of 4-second moments → [(time, open, believed)]."""
    return [(float(t), o, b) for a, e, o, b in spec for t in range(a, e, 4)]


def test_an_alert_fires_once_after_the_wait_and_again_only_after_a_closed():
    s = stream([(0, 200, True, True), (200, 220, False, False), (220, 400, True, True)])
    assert A.fire(s, 60) == [60.0, 280.0]
    assert A.fire(s, 300) == []                        # never believed open for 5 minutes in a row


def test_episodes_are_long_enough_runs_of_truly_open_moments():
    s = stream([(0, 200, True, False), (200, 220, False, False), (220, 240, True, False)])
    assert A.episodes(s, 60) == [(0.0, 196.0)]
    gap = stream([(0, 40, True, False)]) + stream([(100, 140, True, False)])     # a hole of more than one window
    assert A.episodes(gap, 30) == [(0.0, 36.0), (100.0, 136.0)]


def test_correct_false_found_and_delay_by_hand():
    s = stream([(0, 120, True, True), (120, 400, False, True)])      # open 2 minutes, believed open far too long
    r = A.score({"rec": {"fridge": s}}, hours=0.5, wait=60)
    assert (r["alerts"], r["correct"], r["false"]) == (1, 1, 0) and r["found"] == 1 and r["delays"] == [0.0]
    late = stream([(0, 120, True, False), (120, 400, False, True)])  # believed open only after it was closed
    r = A.score({"rec": {"fridge": late}}, hours=0.5, wait=60)
    assert (r["alerts"], r["correct"], r["false"], r["found"], r["episodes"]) == (1, 0, 1, 0, 1)
    assert r["false_per_hour"] == 2.0
