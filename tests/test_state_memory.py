# modules/state_memory.py and evaluation/state_probes.py: what is open or switched on, and how it is tested.
import numpy as np

from evaluation.recording import Part, Recording
from evaluation.state_probes import LastReport, believed, probes, score, sure_stretches
from modules.state_memory import StateMemory, said
from modules.vlm_logger import parse_output

PARAMS = {"habits": {"fridge": {"open_s": 8, "per_hour": 8}, "door": {"open_s": 10, "per_hour": 1},
                     "stove": {"open_s": 520, "per_hour": 2.4}},
          "tells": {g: {"opens": 20, "closes": 0.05, "open": 5, "closed": 0.5, "nothing": 0.9} for g in ("door", "tap", "power")}}


def _window(k, text):
    return {"t": 4.0 * k, "seconds": 4.0, "text": "PLACE: kitchen\n" + text}


def test_a_closing_nobody_saw_is_forgotten_but_a_stove_stays_on():
    m = StateMemory(PARAMS)
    m.update(4, parse_output("DID: opens | fridge | -\nDID: turns on | stove | -"))
    assert m.chance("fridge", 4) > 0.2 and m.chance("stove", 4) > 0.8
    assert m.chance("fridge", 60) < 0.03 and m.chance("stove", 60) > 0.7
    m.update(64, parse_output("DID: turns off | stove | -"))
    assert m.chance("stove", 64) < 0.3


def test_an_action_says_more_than_a_state_line():
    p = parse_output("STATE: fridge = open\nSTATE: tap = off\nDID: closes | fridge | -")
    assert said(p) == {"fridge": "closes", "tap": "closed"}


def test_truth_is_unknown_where_a_label_is_missing():
    labels = [(10, 12, True), (20, 22, False), (30, 32, True), (50, 52, True), (60, 62, False)]
    assert sure_stretches(labels) == [(0.0, 10, False), (12, 20, True), (22, 30, False), (52, 60, True),
                                      (62, float("inf"), False)]
    assert sure_stretches([(10, 12, False), (20, 22, True)]) == [(12, 20, False)]
    assert sure_stretches([]) == []


def test_probes_use_video_time_and_skip_footage_that_is_not_shown():
    parts = [Part("a", "", 100, 140, 0.0), Part("b", "", 0, 40, 40.0, offset=500)]
    rec = Recording("r", "EPIC-KITCHENS-100", "p", "val", parts, parts, 80, not_scored=[(60, 80)])
    labels = {"a": {"fridge": [(109, 111, True), (119, 121, False)]}, "b": {"tap": [(490, 505, True), (512, 513, False)]}}
    got = probes(rec, labels)
    assert [(k, t) for k, t, is_open in got if is_open] == [("fridge", 12.0), ("fridge", 16.0), ("tap", 48.0), ("tap", 52.0)]
    assert max(t for _, t, _ in got) == 60


def test_memories_are_told_only_what_has_happened_by_then():
    rec = Recording("r", "EPIC-KITCHENS-100", "p", "val", [Part("a", "", 0, 40, 0.0)], [Part("a", "", 0, 40, 0.0)], 40)
    ask = [x for x in probes(rec, {"a": {"fridge": [(4, 5, True), (14, 15, False)]}})]
    windows = [_window(0, ""), _window(1, "DID: opens | fridge | -"), _window(3, "STATE: fridge = closed")]
    captions, old = believed(windows, LastReport(states=False), ask), believed(windows, LastReport(), ask)
    truth = np.array([s for _, _, s in ask])
    assert list(captions[truth]) == [1, 1] and score(truth, captions)["closed_found"] < 0.2      # never hears of the closing
    assert score(truth, old)["balanced"] == 1.0


def test_each_group_has_its_own_threshold():
    m = StateMemory(dict(PARAMS, thresholds={"door": 0.1, "tap": 0.5, "power": 0.85}))
    m.update(4, parse_output("DID: opens | fridge | -\nDID: turns on | stove | -"))
    assert m.is_open("fridge", 4) and m.is_open("stove", 4)
    assert not m.is_open("fridge", 60)                                # forgotten after a minute
    m.last["stove"] = (0.8, 4.0)
    assert not m.is_open("stove", 4)                                  # 0.8 is not enough for a stove


def test_thresholds_are_chosen_per_group():
    from evaluation.fit_state_memory import thresholds
    keys = ["fridge"] * 4 + ["stove"] * 4
    is_open = np.array([1, 1, 0, 0, 1, 1, 0, 0], bool)
    p = np.array([0.02, 0.03, 0.001, 0.0, 0.9, 0.8, 0.6, 0.5])
    th = thresholds(keys, is_open, p)
    assert th["door"] == 0.02 and th["power"] == 0.8 and th["tap"] == 0.5        # no tap probes: the default
