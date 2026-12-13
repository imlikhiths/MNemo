# tools/check_features.py: a damaged, missing or incomplete feature file must not pass.
import numpy as np
import pytest

from evaluation.recording import load_recording
from tools import check_features as F

CLIP = {"name": "P99_01_w100", "video": "P99_01", "start": 100.0, "length": 60.0, "person": "P99", "role": "test",
        "dataset": "EPIC-KITCHENS-100"}
ITEMS = [{"set": "epic_test_clips", "id": "epic_P99_01_w100", "entry": CLIP, "clip": True}]


def _hands(path, **change):
    t = np.arange(0, 60, 0.2)
    n = len(t)
    d = {"rec": "epic_P99_01_w100", "t": t, "hands": np.zeros((n, 2, 45)), "ego": np.zeros((n, 2)), "fdiff": np.zeros(n),
         "part": np.zeros(n, int), "det_frame": np.array([0, n - 1]), "det_conf": np.ones(2), "det_box": np.zeros((2, 4)),
         "win_clip": np.zeros((15, 512))} | change
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **d)


def _pictures(path, seconds=60.0, length=1.0):
    t = np.arange(0, seconds, 0.5)
    vec = np.zeros((len(t), 512), np.float16)
    vec[:, 0] = length
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, t=t, vec=vec)


@pytest.fixture
def files(tmp_path):
    hands, pics = tmp_path / "test" / "epic_test_clips" / "epic_P99_01_w100.npz", tmp_path / "clip" / "P99_01_w100.npz"
    _hands(hands)
    _pictures(pics)
    return tmp_path, hands, pics


def _problems(root):
    return F.check_set(ITEMS, str(root / "test"), str(root / "clip"))["problems"]


def test_good_files_pass(files):
    root, _, _ = files
    r = F.check_set(ITEMS, str(root / "test"), str(root / "clip"))
    assert (r["recordings"], r["hands"], r["videos"], r["pictures"], r["problems"]) == (1, 1, 1, 1, [])


@pytest.mark.parametrize("change, words", [
    ({"t": np.r_[np.arange(0, 30, 0.2), np.arange(35, 65, 0.2)]}, "a hole of 5"),
    ({"t": np.arange(0, 60, 0.2) / 2}, "covers 0 to 30 s of 0 to 60 s"),
    ({"fdiff": np.full(300, np.nan)}, "not numbers"),
    ({"hands": np.zeros((10, 2, 45))}, "different lengths"),
    ({"rec": "epic_other"}, "belongs to epic_other"),
    ({"win_clip": np.zeros((3, 512))}, "3 window pictures of 15"),
    ({"det_frame": np.array([300, 301])}, "frames that do not exist")])
def test_every_kind_of_damage_is_named(files, change, words):
    root, hands, _ = files
    _hands(hands, **change)
    assert len(_problems(root)) == 1 and words in _problems(root)[0]


def test_missing_cut_off_and_short_files(files):
    root, hands, pics = files
    hands.write_bytes(hands.read_bytes()[:5000])
    _pictures(pics, seconds=20)
    a, b = _problems(root)
    assert "cannot be read" in a and "covers 0 to 20 s of 0 to 60 s" in b
    hands.unlink()
    pics.unlink()
    assert [p.split(": ")[1] for p in _problems(root)] == ["missing", "missing"]


def test_footage_of_a_session_may_have_camera_off_time_but_no_holes_in_a_video():
    assert F.holes(np.arange(0, 60, 0.2), 0, 60) is None and F.holes(np.arange(0, 60, 0.2), 60, 120).startswith("nothing")
    assert load_recording(CLIP).parts[0].piece == "P99_01_w100"
