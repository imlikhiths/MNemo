# tools/check_features.py
# Are the feature files of a stage all there and undamaged? (TODO F3)
#
#   python -m tools.check_features --stage test --stores <folder> --pictures <folder>
#   python -m tools.check_features --stage dev --sets epic_val_clips charades_sessions
#
# Two kinds of files: the hands and objects of a recording (model/perception_store.py, <stores>/<set>/<recording>.npz),
# and the pictures of a video (intake/pictures.py, <pictures>/<video or piece>.npz). Every file is opened, every number
# in it must be a number, and its times must cover the footage from start to end without a hole. Prints one line per set
# and every problem; the exit code is 1 when there is one.

import argparse
import os
import sys

import numpy as np

from evaluation.recording import CUT_SHORT_S, WINDOW_S, load_recording

HOLE_S = 1.0                    # the longest time without a frame inside one video
EDGE_S = CUT_SHORT_S + 0.5      # how late the first or how early the last frame of a video may be


def holes(t: np.ndarray, start: float, end: float) -> str | None:
    """What is wrong with the times t of one stretch of footage [start, end), or None."""
    t = t[(t >= start - 1e-6) & (t < end + 1e-6)]
    if not len(t):
        return f"nothing between {start:.0f} and {end:.0f} s"
    if t[0] - start > EDGE_S or end - t[-1] > EDGE_S:
        return f"covers {t[0]:.0f} to {t[-1]:.0f} s of {start:.0f} to {end:.0f} s"
    if len(t) > 1 and np.diff(t).max() > HOLE_S:
        return f"a hole of {np.diff(t).max():.1f} s after {t[np.argmax(np.diff(t))]:.0f} s"
    return None


def check_hands(path: str, rec, clip: bool) -> str | None:
    """What is wrong with the hands-and-objects file of a recording, or None. clip: it needs a picture vector per window."""
    with np.load(path, allow_pickle=False) as z:
        d = {k: z[k] for k in z.files}
    n = len(d["t"])
    if str(d["rec"]) != rec.id:
        return f"belongs to {d['rec']}"
    if any(len(d[k]) != n for k in ("hands", "ego", "fdiff", "part")):
        return "its parts have different lengths"
    if any(not np.isfinite(d[k]).all() for k in ("t", "hands", "ego", "fdiff", "det_conf", "det_box", "win_clip")):
        return "has values that are not numbers"
    if n and (np.diff(d["t"]) <= 0).any():
        return "its times do not increase"
    if len(d["det_frame"]) and d["det_frame"].max() >= n:
        return "names frames that do not exist"
    if clip and len(d["win_clip"]) < rec.timeline_s / WINDOW_S - 1:
        return f"has {len(d['win_clip'])} window pictures of {rec.timeline_s / WINDOW_S:.0f}"
    return next((h for p in rec.visible if (h := holes(d["t"], p.at, p.at + p.length))), None)


def check_pictures(path: str, length_s: float) -> str | None:
    with np.load(path, allow_pickle=False) as z:
        t, vec = z["t"].astype(float), z["vec"].astype(float)
    if vec.shape != (len(t), 512) or not np.isfinite(vec).all():
        return "has values that are not numbers" if vec.shape == (len(t), 512) else f"has the shape {vec.shape}"
    if len(vec) and np.abs(np.linalg.norm(vec, axis=1) - 1).max() > 0.01:
        return "its vectors do not have length 1"
    return holes(t, 0.0, length_s)


def look(path: str, check, *args) -> str | None:
    """None: the file is good. Otherwise "missing" or what is wrong."""
    if not os.path.exists(path):
        return "missing"
    try:
        return check(path, *args)
    except Exception as e:                                         # noqa: BLE001 (a cut-off or foreign file)
        return f"cannot be read ({type(e).__name__})"


def check_set(items: list[dict], stores: str | None, pictures: str | None) -> dict:
    """items: entries of one set (model.perception_store.stage_entries). → counts and problems."""
    out = {"recordings": len(items), "hours": 0.0, "hands": 0, "videos": 0, "pictures": 0, "problems": []}
    seen = set()
    for it in items:
        rec = load_recording(it["entry"])
        out["hours"] += sum(p.length for p in rec.parts) / 3600
        if stores:
            wrong = look(os.path.join(stores, it["set"], rec.id + ".npz"), check_hands, rec, it["clip"])
            out["hands"] += wrong is None
            out["problems"] += [f"hands of {it['set']}/{rec.id}: {wrong}"] if wrong else []
        for p in rec.parts:
            if p.piece in seen:
                continue
            seen.add(p.piece)
            out["videos"] += 1
            if pictures:
                wrong = look(os.path.join(pictures, p.piece + ".npz"), check_pictures, p.file_to)
                out["pictures"] += wrong is None
                out["problems"] += [f"pictures of {it['set']}/{p.piece}: {wrong}"] if wrong else []
    return out


def main():
    from model.perception_store import STAGES, split, stage_entries
    home = os.path.expanduser("~/Documents/Engram/datasets/features")
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=list(STAGES), required=True)
    ap.add_argument("--sets", nargs="+", help="only these sets of the stage")
    ap.add_argument("--stores", help="default: the stage's folder on the laptop")
    ap.add_argument("--pictures", default=os.path.join(home, "clip"))
    ap.add_argument("--share", default="0/1", help="i/n: only share i of n, split as model.perception_store does")
    ap.add_argument("--only", choices=["hands", "pictures"], help="check only one kind of file")
    ap.add_argument("--charades-ann", default="data/charades_ann/CharadesEgo")
    a = ap.parse_args()
    stores = None if a.only == "pictures" else a.stores or os.path.join(home, a.stage)
    pictures = None if a.only == "hands" else a.pictures
    i, n = map(int, a.share.split("/"))
    items, problems = split(stage_entries(a.stage, a.charades_ann, a.sets), n, i), []
    print(f"{'set':<20}{'hours':>7}{'recordings':>12}{'hands good':>12}{'videos':>8}{'pictures good':>15}")
    for name in dict.fromkeys(it["set"] for it in items):
        r = check_set([it for it in items if it["set"] == name], stores, pictures)
        print(f"{name:<20}{r['hours']:>7.1f}{r['recordings']:>12}{r['hands'] if stores else '-':>12}{r['videos']:>8}"
              f"{r['pictures'] if pictures else '-':>15}")
        problems += r["problems"]
    for p in problems[:40]:
        print("  " + p)
    if len(problems) > 40:
        print(f"  … and {len(problems) - 40} more")
    print(f"{len(problems)} problems" if problems else "every file is there and undamaged")
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
