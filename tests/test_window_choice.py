# evaluation/window_choice.py: the cheap version of Mnemo, which describes only the moments its small models choose (A0.19).
from evaluation import window_choice as W
from evaluation.recording import Part, Recording


def _rec(gaps=False):
    all_ = [Part("v", "", 0.0, 200.0, 0.0)]
    seen = [Part("v", "", 0.0, 80.0, 0.0), Part("v", "", 120.0, 200.0, 120.0)] if gaps else all_
    return Recording("r", "X", "p", "val", all_, seen, 200.0, gaps=gaps)


def test_either_model_can_ask_for_a_window_and_one_is_described_every_20_seconds():
    ks = list(range(50))
    on = W.choose(_rec(), ks, {7: 0.55, 8: 0.54}, {13: W.DETECTOR_THRESHOLD, 14: 0.49})
    assert on[0] and on[7] and on[13] and not on[8] and not on[14]
    picked = [k for k in ks if on[k]]
    assert max(b - a for a, b in zip(picked, picked[1:])) == 5                     # 20 s
    assert W.choose(_rec(), ks, None, None)[0]                                      # no model: the heartbeat alone


def test_after_camera_off_time_the_first_window_is_described_and_unfilmed_windows_do_not_exist():
    rec = _rec(gaps=True)
    ks = W.visible_windows(rec, list(range(50)))
    assert ks == list(range(20)) + list(range(30, 50))
    assert W.choose(rec, ks, {}, {})[30]


def test_the_diary_of_the_chosen_moments_is_the_full_diary_without_the_other_windows():
    windows = [{"k": k, "t": 4.0 * k, "ts": f"2026-11-02T09:00:{4 * k:02d}", "seconds": 4.0, "n": 8, "called": True, "check": [],
                "text": f"PLACE: kitchen\nDID: {v} | {o} | -", "dt": 1.0, "cached": False}
               for k, (v, o) in enumerate([("picks up", "cup"), ("drinks", "water"), ("puts down", "cup")])]
    diary = {"job": {"style": "states-nocheck"}, "windows": windows}
    assert [r["verb"] for r in W.chosen_diary(diary, [0, 1, 2])] == ["picks up", "drinks", "puts down"]
    assert [r["verb"] for r in W.chosen_diary(diary, [1])] == ["drinks"]


def test_thresholds_are_those_of_the_gates():
    import json
    with open("evaluation/gate_results/g1.json") as f:
        g1 = json.load(f)
    assert g1["window"]["threshold"] == W.DETECTOR_THRESHOLD and g1["model"].endswith(W.DETECTOR_MODEL.split("/")[-1])
    with open("evaluation/gate_results/g2.md") as f:
        assert f"| {W.GATE_THRESHOLD:.2f} **(chosen)** |" in f.read()
