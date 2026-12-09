# Gate G1 (evaluation/gate_g1.py, amendment A0.12): how events found, flagged windows and the two thresholds are
# counted, with the borders exactly as the plan words them.
import numpy as np

from evaluation.gate_g1 import at, decide, flatten, overlaps


def test_a_window_overlaps_an_event_only_if_they_share_time():
    assert overlaps(1, 5.0, 6.0)                      # window 1 is [4, 8)
    assert overlaps(1, 7.9, 9.0)
    assert not overlaps(1, 8.0, 9.0)                  # starts where the window ends
    assert not overlaps(1, 2.0, 4.0)                  # ends where the window starts


def test_counting_on_a_small_recording():
    scores = [{0: 0.1, 1: 0.9, 2: 0.2, 3: 0.6, 4: 0.05}]
    events = [[(4.5, 6.0), (17.0, 19.0), (30.0, 31.0)]]          # windows 1, 4, and none (it can never be found)
    w_score, w_on, e_best = flatten(scores, events)
    assert list(w_on) == [False, True, False, False, True]
    assert list(e_best) == [0.9, 0.05, -1.0]
    r = at(0.5, w_score, w_on, e_best)
    assert (r["found"], r["events"], r["flagged"], r["flagged_on_event"]) == (1, 3, 2, 1)
    assert r["precision"] == 0.5


def test_flagging_everything_is_not_precise():
    """Every window flagged: precision is the share of windows on an event, not 100% (no shortcut through G1)."""
    w_score, w_on, e_best = flatten([{k: 0.0 for k in range(10)}], [[(0.0, 4.0)]])
    r = at(0.0, w_score, w_on, e_best)
    assert r["recall"] == 1.0 and r["precision"] == 0.1


def test_the_window_threshold_is_the_highest_that_finds_90_percent():
    # ten events, one window each; the event in window k has score k / 10
    scores = [{k: k / 10 for k in range(10)}]
    events = [[(4.0 * k + 1, 4.0 * k + 2) for k in range(10)]]
    d = decide(*flatten(scores, events))
    assert d["window"]["threshold"] == 0.1 and d["window"]["found"] == 9      # 0.2 would find only 8
    assert d["passes"] and d["flags"]["threshold"] == 0.3                      # 7 of 10 found, every flag right


def test_g1_needs_both_70_percent_found_and_30_percent_right():
    # one event per recording in window 0 (score 0.9); 2 or 3 empty windows per recording with the same score
    def case(empty):
        scores = [{0: 0.9, **{k: 0.9 for k in range(1, 1 + empty)}} for _ in range(10)]
        return decide(*flatten(scores, [[(1.0, 2.0)]] * 10))
    assert case(2)["passes"] and case(2)["flags"]["precision"] == 1 / 3       # a third: passes
    assert not case(3)["passes"] and case(3)["flags"] is None                 # 25%: fails at every threshold
