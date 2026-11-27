# journal/sets/*.json: the frozen validation and test sets of the journal study keep their promises.
import json
import os

import pytest

from journal.sets import GAP_SHARE, SESSION_MAX_S, SESSION_MIN_S, simulated_gaps

SETS = os.path.join(os.path.dirname(__file__), "..", "journal", "sets")


def _load(name):
    with open(os.path.join(SETS, f"{name}.json")) as f:
        return json.load(f)


def _overlap(a0, a1, b0, b1):
    return a0 < b1 and b0 < a1


def test_new_clips_never_touch_used_pieces_sessions_or_each_other():
    used = _load("epic_previously_used")
    clips = _load("epic_test_clips") + _load("epic_val_clips")
    session_videos = {p["video"] for s in _load("epic_sessions") for p in s["parts"]}
    for i, c in enumerate(clips):
        assert c["video"] not in session_videos
        assert not any(u["video"] == c["video"] and _overlap(c["start"], c["start"] + 60, u["start"],
                                                             u["start"] + u["length"]) for u in used)
        assert not any(d["video"] == c["video"] and _overlap(c["start"], c["start"] + 60, d["start"], d["start"] + 60)
                       for d in clips[:i])


def test_clip_people_by_role():
    assert {c["person"] for c in _load("epic_test_clips")} <= {"P02", "P06", "P08", "P14", "P26"}
    assert {c["person"] for c in _load("epic_val_clips")} <= {"P04", "P21", "P22", "P27", "P31"}
    assert len(_load("epic_test_clips")) == 100


def test_sessions_are_continuous_disjoint_and_20_to_30_min():
    seen = set()
    for s in _load("epic_sessions"):
        assert SESSION_MIN_S - 1 <= s["recorded_s"] <= SESSION_MAX_S + 1
        vids = [p["video"] for p in s["parts"]]
        assert not seen & set(vids)
        seen |= set(vids)
        for a, b in zip(s["parts"], s["parts"][1:]):
            assert b["at_s"] >= a["at_s"] + (a["to_s"] - a["from_s"]) - 0.01     # in order, never overlapping
        for a, b in s["not_scored"]:
            assert 0 <= a < b <= s["timeline_s"]


def test_charades_test_people_never_trained_on():
    ses = _load("charades_sessions")
    test = {s["person"] for s in ses if s["role"] == "test"}
    val = {s["person"] for s in ses if s["role"] == "val"}
    assert len(test) == 27 and not test & val
    assert "KFGP" not in test                                    # filmed in both official splits


@pytest.mark.parametrize("name", ["epic_sessions", "charades_sessions", "adl_sessions"])
def test_simulated_gaps_cover_15_percent_inside_the_recording(name):
    for s in _load(name):
        g = s["camera_off_gaps"]
        assert 1 <= len(g) <= 3
        assert abs(sum(b - a for a, b in g) - GAP_SHARE) < 0.002
        assert g[0][0] >= 0.05 and g[-1][1] <= 0.95
        assert all(b[0] - a[1] >= 0.02 for a, b in zip(g, g[1:]))
        assert g == simulated_gaps(s["id"])                       # seeded: the same every time


def test_train_pieces_only_from_train_people_and_never_overlap():
    pieces = _load("epic_train_pieces")
    assert not {p["person"] for p in pieces} & {"P02", "P06", "P08", "P14", "P26", "P04", "P21", "P22", "P27", "P31"}
    for i, p in enumerate(pieces):
        assert not any(q["video"] == p["video"] and _overlap(p["start"], p["start"] + 60, q["start"], q["start"] + 60)
                       for q in pieces[:i])


def test_fetch_list_covers_every_epic_piece_once():
    from journal.fetch_epic import jobs
    j = jobs()
    assert len({(sub, name) for sub, name, *_ in j}) == len(j)
    n_parts = sum(len(s["parts"]) for s in _load("epic_sessions"))
    assert sum(sub == "sessions" for sub, *_ in j) == n_parts
    assert sum(sub == "clips" for sub, *_ in j) == len(_load("epic_test_clips")) + len(_load("epic_val_clips"))
