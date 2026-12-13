# evaluation/window_choice.py
# ENGRAM with chosen moments, the cheap way to run it (docs/evaluation_plan.md, amendment A0.19): which 4-s windows our
# small models would send to Qwen, and the diary Mnemo would then have.
#
#   python -m evaluation.window_choice --jobs evaluation/jobs/<answers>.json --diaries DIR --stores DIR --pictures DIR
#        adds to every job "chosen": the windows described (evaluation/run_answers.py, system engram-chosen)
#
# A window is described when the action model's score reaches GATE_THRESHOLD (gate G2; hand features of
# model/perception_store.py), or the intake detector's score reaches DETECTOR_THRESHOLD (gate G1; picture features of
# intake/pictures.py), and at least every 20 s, and when footage starts again (evaluation/selectors.py).
# Every window is described without looking at the others (A0.7: no CHECK line), so the diary of the chosen moments is
# the full diary's Qwen answers for those windows, read again by the same parser and state memory. No GPU is needed.

import argparse
import json
import os

from evaluation import selectors as S
from evaluation.diary_runner import diary_rows
from evaluation.recording import Recording, after_off

GATE_MODEL = "models/small/gate_seed0.pt"
GATE_THRESHOLD = 0.55                                   # G2, 5 Dec 2026
DETECTOR_MODEL = "models/small/intake_pictures_seed1.pt"
DETECTOR_THRESHOLD = 0.49995899200439453                # G1, 9 Dec 2026: finds 90% of the validation events


def choose(rec: Recording, ks: list[int], gate: dict[int, float] | None, detector: dict[int, float] | None) -> dict[int, bool]:
    """{window: described?}. gate, detector: their score per window (None: not run on this recording)."""
    on = {k: float((gate or {}).get(k, 0.0) >= GATE_THRESHOLD or (detector or {}).get(k, 0.0) >= DETECTOR_THRESHOLD) for k in ks}
    return S.gate(ks, on, 1.0, after_off(rec, ks))


def chosen_diary(diary: dict, chosen) -> list[dict]:
    """The diary lines when only the windows in `chosen` had been described."""
    keep = set(chosen)
    return diary_rows(dict(diary, windows=[w for w in diary["windows"] if w["k"] in keep]))


def visible_windows(rec: Recording, ks: list[int]) -> list[int]:
    """Of the windows of the whole recording, those with footage under this camera-off condition."""
    from evaluation.recording import WINDOW_S
    return [k for k in ks if any(min((k + 1) * WINDOW_S, p.at + p.length) - max(k * WINDOW_S, p.at) > 0.5 for p in rec.visible)]


def scores(rec: Recording, set_name: str, stores: str, pictures: str, gate, detector) -> tuple[dict | None, dict | None]:
    from evaluation.gate_g1 import window_scores
    from model.perception_store import features_for, load
    store = os.path.join(stores, set_name, f"{rec.id}.npz")
    g = None
    if os.path.exists(store):
        st = load(store)
        g = S.model_scores(gate, features_for(st, rec), st, "small")
    d = window_scores(detector, rec, pictures) if all(
        os.path.exists(os.path.join(pictures, f"{p.piece}.npz")) for p in rec.visible) else None
    return g, d


def main():
    from evaluation.jobs import load_set, rec_id
    from evaluation.recording import load_recording
    from model.small_tcn import load as load_small
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", required=True)
    ap.add_argument("--diaries", required=True, help="folder with diaries/states/ (its windows)")
    ap.add_argument("--stores", default=os.path.expanduser("~/Documents/Engram/datasets/features/dev"))
    ap.add_argument("--pictures", default=os.path.expanduser("~/Documents/Engram/datasets/features/clip"))
    ap.add_argument("--allow-missing", action="store_true", help="validation only: go on without one model's features")
    a = ap.parse_args()
    gate, detector = load_small(GATE_MODEL), load_small(DETECTOR_MODEL)
    sets = {rec_id(e): s for s in ("epic_sessions", "charades_sessions", "adl_sessions", "epic_test_clips", "epic_val_clips")
            for e in load_set(s)}
    with open(a.jobs) as f:
        d = json.load(f)
    total = [0, 0]
    for j in d["jobs"]:
        rec = load_recording(j["rec"], gaps=j["gaps"])
        with open(os.path.join(a.diaries, "diaries", "states", f"{rec.id}__nogap.json")) as f:
            ks = visible_windows(rec, [w["k"] for w in json.load(f)["windows"]])
        g, det = scores(rec, sets[rec.id], a.stores, a.pictures, gate, detector)
        missing = [n for n, x in (("hand features", g), ("picture features", det)) if x is None]
        assert not missing or a.allow_missing, f"{rec.id}: no {' and no '.join(missing)}"
        j["chosen"] = [k for k, on in choose(rec, ks, g, det).items() if on]
        total[0] += len(j["chosen"])
        total[1] += len(ks)
        print(f"{rec.id}{' (gaps)' if j['gaps'] else ''}: {len(j['chosen'])} of {len(ks)} windows"
              + (f"; without {', '.join(missing)}" if missing else ""), flush=True)
    with open(a.jobs, "w") as f:
        json.dump(d, f)
    print(f"{total[0]} of {total[1]} windows ({total[0] / max(1, total[1]):.0%}) described; written into {a.jobs}")


if __name__ == "__main__":
    main()
