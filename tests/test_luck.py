# evaluation/luck.py: only what is found above the luck level counts.
import numpy as np
import pytest

from evaluation.luck import gain, luck_level, moved, moves


def _found(truth):
    """True moments with a diary line at most 2 s away."""
    return lambda rows: sum(any(abs(r["t"] - t) <= 2 for r in rows) for t in truth)


def _rows(times):
    return [{"t": float(t), "t_end": float(t) + 4.0} for t in times]


def test_moves_stay_away_from_the_right_time():
    assert list(moves(60)) == [10, 15, 20, 25, 30, 35, 40, 45, 50]
    long = moves(1800)
    assert min(long) == 180 and max(long) == 1620
    with pytest.raises(ValueError):
        moves(15)


def test_lines_come_back_at_the_start():
    r = moved([{"t": 55.0, "t_end": 59.0, "verb": "opens"}], 10, 60)[0]
    assert (r["t"], r["t_end"], r["verb"]) == (5.0, 9.0, "opens")


def test_exact_lines_have_almost_no_luck_and_a_line_everywhere_is_all_luck():
    truth = [5.0, 31.0]
    exact = _rows(truth)
    assert _found(truth)(exact) == 2 and luck_level(exact, 60, _found(truth))[0] < 0.5
    everywhere = _rows(range(0, 60, 2))                             # says the same thing all the time
    assert _found(truth)(everywhere) == 2 and luck_level(everywhere, 60, _found(truth))[0] == 2


def test_several_scores_at_once():
    f = _found([5.0])
    assert luck_level(_rows([5]), 60, lambda rows: (f(rows), len(rows))).tolist()[1] == 1


def test_gain_is_paired_and_has_a_range():
    good, bad = [(5, 1)] * 10, [(5, 5)] * 10                        # both "find" 5; for one of them it is luck
    assert gain(bad)["gain"] == 0
    g = gain(good, bad)
    assert g["gain"] == 40 and g["low"] == g["high"] == 40
    rng = np.random.default_rng(1)
    noise = [(float(x), 0.0) for x in rng.normal(0, 1, 30)]
    g = gain(noise)
    assert g["low"] < 0 < g["high"]
