# model/perception_store.py
# One perception pass per recording (laptop CPU), stored so that every later step can be computed without the
# video. Per frame at 5 fps:
#   t, hands (up to 2: present, left?, score, 21 landmarks), detections (COCO class, conf, box), camera motion,
#   frame difference (mean absolute change of a 64x36 grey image since the previous frame of the same stretch)
# Per 4-s window: CLIP vector of its middle frame (for the "CLIP novelty" window selector).
#
# Perception is stateless per frame (MediaPipe in IMAGE mode, YOLO), except camera motion and frame difference,
# which compare with the previous frame. So features for ANY camera-off condition can be rebuilt exactly from this
# store (features_for): reset at the start of every visible stretch, with the first frame's motion set to zero,
# just as a fresh run would do.
#
#   python -m model.perception_store --stage dev --roots roots.json --out <folder> --share 0/2 --proc 0/4

import argparse
import faulthandler
import json
import os
import sys
import time

import numpy as np

import config as C
from evaluation.recording import WINDOW_S, Recording, frames, load_recording

FPS = 5          # frames per second for the v2 small models. On the old EPIC features, validation people only, 5 frames/s
                 # scored 0.601 +- 0.025 against 0.620 +- 0.030 at 10 (4 seeds): no clear loss, half the work


def _gray_small(image):
    import cv2
    return cv2.resize(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), (64, 36), interpolation=cv2.INTER_AREA).astype(
        np.float32)


def perceive(rec: Recording, perception, clip=None) -> dict:
    """The perception store of one recording (no camera-off blocks: rec.gaps must be False)."""
    assert not rec.gaps, "perceive the full recording; camera-off blocks are applied later (features_for)"
    names: list[str] = []
    name_ix: dict[str, int] = {}
    t, hands, ego, fdiff, dets, part_ix = [], [], [], [], [], []
    win_k, win_vec = [], []
    prev_gray, prev_part = None, None
    cur_k, cur_frames = None, []

    def flush_window():
        if clip is not None and cur_frames:
            win_k.append(cur_k)
            win_vec.append(clip.embed([cur_frames[len(cur_frames) // 2]])[0])

    for f in frames(rec, FPS):
        part = next(i for i, p in enumerate(rec.visible) if p.at - 1e-6 <= f.t < p.at + p.length + 1e-6)
        if part != prev_part:                                   # a new stretch: no "previous frame"
            perception.reset()
            prev_gray = None
        obs = perception(f)
        h = np.zeros((2, 45), np.float32)
        for i, hd in enumerate(obs.hands[:2]):
            h[i, 0], h[i, 1], h[i, 2] = 1.0, hd.label == "Left", hd.score
            h[i, 3:] = hd.landmarks.reshape(-1)
        g = _gray_small(f.image)
        fdiff.append(0.0 if prev_gray is None else float(np.abs(g - prev_gray).mean()))
        prev_gray, prev_part = g, part
        for d in obs.detections:
            if d.obj not in name_ix:
                name_ix[d.obj] = len(names)
                names.append(d.obj)
            dets.append((len(t), name_ix[d.obj], d.conf, *d.box))
        t.append(f.t)
        hands.append(h)
        ego.append(np.asarray(obs.ego, np.float32))
        part_ix.append(part)
        k = int(f.t // WINDOW_S)
        if k != cur_k:
            flush_window()
            cur_k, cur_frames = k, []
        if clip is not None:
            cur_frames.append(f.image)
    flush_window()
    dets = np.array(dets, np.float32).reshape(-1, 7)
    return {"rec": rec.id, "t": np.array(t, np.float64), "hands": np.array(hands, np.float32).reshape(-1, 2, 45),
            "ego": np.array(ego, np.float32).reshape(-1, 2), "fdiff": np.array(fdiff, np.float32),
            "part": np.array(part_ix, np.int32), "det_frame": dets[:, 0].astype(np.int64),
            "det_cls": dets[:, 1].astype(np.int32), "det_conf": dets[:, 2], "det_box": dets[:, 3:7],
            "names": np.array(names), "win_k": np.array(win_k, np.int32),
            "win_clip": np.array(win_vec, np.float32).reshape(-1, 512)}


def save(store: dict, path: str):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".part.npz"
    np.savez_compressed(tmp, **store)
    os.replace(tmp, path)


def load(path: str) -> dict:
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def observations(store: dict, idx: np.ndarray):
    """FrameObs for the frames idx (in order)."""
    from modules.types import Detection, FrameObs, Hand
    by_frame: dict[int, list] = {}
    for j in np.flatnonzero(np.isin(store["det_frame"], idx)):
        by_frame.setdefault(int(store["det_frame"][j]), []).append(j)
    names = [str(x) for x in store["names"]]
    for i in idx:
        hs = []
        for h in store["hands"][i]:
            if h[0] > 0:
                hs.append(Hand(label="Left" if h[1] > 0.5 else "Right", landmarks=h[3:].reshape(21, 2).astype(np.float64),
                               score=float(h[2])))
        ds = [Detection(obj=names[store["det_cls"][j]], conf=float(store["det_conf"][j]),
                        box=tuple(float(x) for x in store["det_box"][j])) for j in by_frame.get(int(i), [])]
        yield FrameObs(t=float(store["t"][i]), hands=hs, detections=ds, ego=store["ego"][i].astype(np.float64))


def stretches(store: dict, rec: Recording) -> list[np.ndarray]:
    """Frame indices of each visible stretch of `rec` (with or without camera-off blocks), in order."""
    out = []
    for p in rec.visible:
        idx = np.flatnonzero((store["t"] >= p.at - 1e-6) & (store["t"] < p.at + p.length - 1e-6))
        if len(idx):
            out.append(idx)
    return out


def features_for(store: dict, rec: Recording, extractor_cls=None):
    """[(frame indices, features)] per visible stretch, computed as a fresh run would: the extractor is reset at
    each stretch and the stretch's first frame has no camera motion. extractor_cls: modules.features.
    FeatureExtractor (105-d, default) or intake.features.IntakeFeatures (110-d)."""
    if extractor_cls is None:
        from modules.features import FeatureExtractor as extractor_cls
    fx = extractor_cls()
    out = []
    for idx in stretches(store, rec):
        fx.reset()
        feats = []
        for n, obs in enumerate(observations(store, idx)):
            if n == 0:
                obs.ego = np.zeros(2)
            feats.append(fx(obs))
        out.append((idx, np.stack(feats)))
    return out


def window_mean(store: dict, idx: np.ndarray, values: np.ndarray) -> dict[int, float]:
    """{window k: mean of values over its frames}."""
    ks = (store["t"][idx] // WINDOW_S).astype(int)
    out: dict[int, list] = {}
    for k, v in zip(ks, values):
        out.setdefault(int(k), []).append(float(v))
    return {k: float(np.mean(v)) for k, v in out.items()}


# ── the run ──
# dev   what training and the validation decisions need; test   only for the final test runs
# (set name, which roles, CLIP window vectors needed for the CLIP-novelty baseline?)
STAGES = {"dev": [("epic_train_pieces", {"train"}, False), ("epic_val_clips", {"val"}, True),
                  ("epic_sessions", {"val"}, False), ("charades_train", {"train"}, False),
                  ("charades_sessions", {"val"}, False)],
          "test": [("epic_test_clips", {"test"}, True), ("epic_sessions", {"test"}, False),
                   ("charades_sessions", {"test"}, False), ("adl_sessions", {"test"}, True)]}


def seconds(entry: dict) -> float:
    return float(entry.get("recorded_s") or entry.get("length") or entry.get("timeline_s") or 1800.0)


def stage_entries(stage: str, charades_ann: str, only: list[str] | None = None) -> list[dict]:
    """[{set, id, entry, clip}] of a stage (only: just these sets)."""
    from evaluation.sets import SETS_DIR
    if unknown := set(only or []) - {name for name, _, _ in STAGES[stage]}:
        raise ValueError(f"not part of stage {stage}: {sorted(unknown)}")
    out = []
    for name, roles, clip in STAGES[stage]:
        if only and name not in only:
            continue
        if name == "charades_train":
            from model.train_small import charades_train_entries
            entries = charades_train_entries(charades_ann)
        else:
            with open(os.path.join(SETS_DIR, f"{name}.json")) as f:
                entries = json.load(f)
        out += [{"set": name, "id": e.get("id") or f"epic_{e['name']}", "entry": e, "clip": clip}
                for e in entries if e["role"] in roles]
    return out


def split(items: list[dict], n: int, i: int) -> list[dict]:
    """Share i of n, balanced by video length (longest first to the least-loaded share; deterministic)."""
    load, mine = [0.0] * n, []
    for it in sorted(items, key=lambda x: (-seconds(x["entry"]), x["set"], x["id"])):
        k = min(range(n), key=lambda j: (load[j], j))
        load[k] += seconds(it["entry"])
        if k == i:
            mine.append(it)
    return mine


def videos_needed(items: list[dict]) -> dict:
    """{"charades": [ids], "adl": [files]} to download for these recordings."""
    ch = sorted({p["video"] for x in items if x["entry"]["dataset"] == "Charades-Ego" for p in x["entry"]["parts"]})
    return {"charades": ch, "adl": sorted({x["entry"]["video"] for x in items if x["entry"]["dataset"] == "ADL"})}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=list(STAGES), required=True)
    ap.add_argument("--roots", required=True, help='JSON file: {"epic": ..., "charades": ..., "adl": ...}')
    ap.add_argument("--out", required=True, help="one sub-folder per set")
    ap.add_argument("--sets", nargs="+", default=None, help="only these sets of the stage, e.g. epic_val_clips")
    ap.add_argument("--share", default="0/1", help="i/n: this run's share of the stage")
    ap.add_argument("--proc", default="0/1", help="i/n: this process's part of the share")
    ap.add_argument("--charades-ann", default="data/charades_ann/CharadesEgo")
    ap.add_argument("--threads", type=int, default=1, help="torch threads of this process")
    ap.add_argument("--deadline-min", type=float, default=None, help="no new recording starts after this")
    ap.add_argument("--limit", type=int, default=None, help="only the N shortest recordings (for a test)")
    a = ap.parse_args()
    faulthandler.enable()                                      # a crash inside a C library still prints where
    # A hard limit, read when torch loads. torch.set_num_threads is not enough: the detector (ultralytics) raises it
    # again to 8 in every process, and parallel processes then fight for the processor.
    os.environ["OMP_THREAD_LIMIT"] = os.environ["OMP_NUM_THREADS"] = str(a.threads)
    assert "torch" not in sys.modules, "torch is already loaded, so the thread limit would have no effect"
    import cv2
    import torch
    torch.set_num_threads(a.threads)
    cv2.setNumThreads(1)
    if os.environ.get("MNEMO_NO_MKLDNN"):
        torch.backends.mkldnn.enabled = False
    with open(a.roots) as f:
        roots = json.load(f)
    i, n = map(int, a.share.split("/"))
    p, m = map(int, a.proc.split("/"))
    todo = split(split(stage_entries(a.stage, a.charades_ann, a.sets), n, i), m, p)
    if a.limit:
        todo = sorted(todo, key=lambda x: seconds(x["entry"]))[:a.limit]
    from modules.perception import Perception
    perception = Perception(any_object=True, own_hands_only=False)     # public data: any hand, any COCO object
    clip, t_start, frames_done = None, time.time(), 0
    for k, it in enumerate(todo, 1):
        path = os.path.join(a.out, it["set"], it["id"] + ".npz")
        if os.path.exists(path):
            continue
        if a.deadline_min is not None and (time.time() - t_start) / 60 > a.deadline_min:
            print(f"DEADLINE: {len(todo) - k + 1} recordings not started", flush=True)
            break
        try:
            rec = load_recording(it["entry"], roots)
            if it["clip"] and clip is None:
                from modules.landmarks import ClipEmbedder
                clip = ClipEmbedder()
            store = perceive(rec, perception, clip if it["clip"] else None)
        except Exception as err:                               # noqa: BLE001 (one broken video must not stop the run)
            print(f"MISSING {it['set']}/{it['id']}: {type(err).__name__}: {err}", flush=True)
            continue
        save(store, path)
        frames_done += len(store["t"])
        print(f"done {it['set']}/{it['id']} {len(store['t'])} frames | "
              f"{frames_done / (time.time() - t_start):.1f} frames/s", flush=True)
    print("FINISHED", flush=True)


if __name__ == "__main__":
    main()
