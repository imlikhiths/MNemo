# evaluation/selectors.py: ENGRAM's window decisions and the matched selectors.
import numpy as np

from evaluation.selectors import clip_novelty, gate, random_pick, top_k, uniform


def test_gate_threshold_heartbeat_and_after_camera_off():
    ks = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 20, 21]            # windows 12-19 are camera-off time
    score = {3: 0.9}
    d = gate(ks, score, 0.6, forced={0, 20}, heartbeat=5)
    called = [k for k in ks if d[k]]
    # 0 forced, 3 by score, 8 by the heartbeat (5 windows after 3), 20 forced after camera-off, nothing else
    assert called == [0, 3, 8, 20]


def test_top_k_keeps_forced_windows_and_the_budget():
    ks = list(range(10))
    score = {k: float(k) for k in ks}
    d = top_k(ks, score, 4, forced={0})
    assert sorted(k for k in ks if d[k]) == [0, 7, 8, 9]


def test_uniform_and_random_use_the_budget_exactly():
    ks = [0, 1, 2, 5, 6, 7, 8, 9]
    assert sum(uniform(ks, 3).values()) == 3
    assert sum(random_pick(ks, 3, 0, "r").values()) == 3
    assert random_pick(ks, 3, 0, "r") == random_pick(ks, 3, 0, "r")           # seeded


def test_clip_novelty_is_high_for_a_new_scene():
    v = np.array([[1, 0], [1, 0.01], [0, 1]], np.float32)
    v = np.pad(v, ((0, 0), (0, 510)))
    store = {"win_k": np.array([0, 1, 2]), "win_clip": v}
    n = clip_novelty(store, [0, 1, 2])
    assert n[0] == 1.0 and n[1] < 0.01 and n[2] > 0.9
