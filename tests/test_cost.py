# evaluation/cost.py (SE3): blocks of windows and the delay of a live GPU worker, on made-up windows with known answers.
import pytest

from evaluation.cost import blocks, delays


def windows(ks, dt=1.0):
    return [{"k": k, "t": 4.0 * k, "seconds": 4.0, "dt": dt} for k in ks]


def test_every_window_makes_blocks_of_eight():
    assert [len(b) for b in blocks(windows(range(20)))] == [8, 8, 4]


def test_sparse_windows_do_not_wait_longer_than_32_seconds_for_company():
    b = blocks(windows([0, 1, 9, 30, 31]))
    assert [[w["k"] for w in x] for x in b] == [[0, 1], [9], [30, 31]]


def test_delay_by_hand():
    # 8 windows end at 4, 8, …, 32 s; the block starts at 32 s and takes 8 × 1 s: all lines are written at 40 s
    d = delays(windows(range(8)))
    assert d.tolist() == pytest.approx([36, 32, 28, 24, 20, 16, 12, 8])
    # one by one, each 5 s long while a window lasts 4 s: the queue grows by 1 s per window
    assert delays(windows(range(3), dt=5.0), size=1).tolist() == pytest.approx([5, 6, 7])
