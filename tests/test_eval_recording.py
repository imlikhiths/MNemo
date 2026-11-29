# evaluation/recording.py: sessions, simulated camera-off blocks, frames in session time, windows.
import cv2
import numpy as np

from evaluation.recording import (Part, Recording, _subtract, after_off, frames, load_recording, recorded_to_session,
                               windows)


def _video(path, seconds, fps=10, w=64, h=48):
    """A test video whose frame i has brightness (20 * i) % 240: neighbouring frames always differ."""
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for i in range(int(seconds * fps)):
        out.write(np.full((h, w, 3), (20 * i) % 240, np.uint8))
    out.release()
    return str(path)


def _rec(parts, timeline, off=()):
    return Recording("r", "test", "p", "test", parts, _subtract(parts, list(off)), timeline, list(off))


def test_blocks_are_fractions_of_recorded_time_and_skip_the_gap_between_videos():
    parts = [Part("a", "a.mp4", 0, 100, 0), Part("b", "b.mp4", 0, 100, 400)]     # 300 s off between them
    # 40%-60% of 200 s recorded = recorded 80..120 = a 80..100 and b 0..20
    assert recorded_to_session(parts, [[0.4, 0.6]]) == [(80.0, 100.0), (400.0, 420.0)]


def test_subtract_splits_a_part_and_keeps_file_times():
    vis = _subtract([Part("a", "a.mp4", 10, 70, 0)], [(20, 30)])
    assert [(p.file_from, p.file_to, p.at) for p in vis] == [(10, 30, 0), (40, 70, 30)]


def test_frames_follow_session_time_across_files_and_blocks(tmp_path):
    a, b = _video(tmp_path / "a.mp4", 6), _video(tmp_path / "b.mp4", 4)
    parts = [Part("a", a, 0, 6, 0), Part("b", b, 0, 4, 66)]                    # 60 s off between the videos
    rec = _rec(parts, 70, off=[(2.0, 3.0)])                                     # camera off 2-3 s in video a
    got = [(round(f.t, 2), int(f.image[0, 0, 0])) for f in frames(rec, fps=2)]
    ts = [t for t, _ in got]
    assert ts == [0.0, 0.5, 1.0, 1.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 66.0, 66.5, 67.0, 67.5, 68.0, 68.5, 69.0, 69.5]
    # frame content matches the file time: 10-fps files, so session 3.5 s is frame 35 of a, 67.0 s frame 10 of b
    def decoded(path):
        cap, out = cv2.VideoCapture(path), []
        while True:
            ok, im = cap.read()
            if not ok:
                return out
            out.append(int(im[0, 0, 0]))
    va, vb = decoded(a), decoded(b)
    assert dict(got)[3.5] == va[35] and dict(got)[1.5] == va[15] and dict(got)[67.0] == vb[10]


def test_windows_and_the_window_after_camera_off(tmp_path):
    a = _video(tmp_path / "a.mp4", 20)
    rec = _rec([Part("a", a, 0, 20, 0)], 20, off=[(5.0, 9.0)])
    wins = [(k, len(fs)) for k, fs in windows(rec, fps=2)]
    assert wins == [(0, 8), (1, 2), (2, 6), (3, 8), (4, 8)]                    # window 1 keeps 4.0-4.5 s only
    assert after_off(rec, [k for k, _ in wins]) == {0, 2}                      # footage resumes at 9 s


def test_load_epic_clip_maps_video_time(tmp_path):
    (tmp_path / "clips").mkdir()
    _video(tmp_path / "clips" / "P02_02_w124.mp4", 3)
    entry = {"dataset": "EPIC-KITCHENS-100", "name": "P02_02_w124", "video": "P02_02", "start": 124.0,
             "length": 60.0, "person": "P02", "role": "test"}
    rec = load_recording(entry, {"epic": str(tmp_path)})
    assert rec.id == "epic_P02_02_w124" and rec.to_session("P02_02", 130.0) == 6.0
    assert rec.to_session("P02_02", 10.0) is None


def test_test_video_frames_are_distinguishable(tmp_path):
    cap, vals = cv2.VideoCapture(_video(tmp_path / "c.mp4", 3)), []
    while True:
        ok, im = cap.read()
        if not ok:
            break
        vals.append(int(im[0, 0, 0]))
    assert all(a != b for a, b in zip(vals, vals[1:]))
