# evaluation/selectors.py
# Which windows each system sends to the VLM (analysis plan, section 3).
#
# Per-window signals are computed from the perception store (model/perception_store.py) for one recording under one
# camera-off condition. Only windows that the runner will see (at least 2 VLM frames, evaluation.recording.windows)
# get a decision; windows inside camera-off time do not exist.
#
#   ENGRAM            window score >= threshold, or the heartbeat (20 s without a call), or the first window
#                     after camera-off time (the scene must be described again)
#   matched selectors the SAME number of calls per recording as ENGRAM, the top-scoring windows by:
#                     uniform (evenly spaced), random (seeded), frame difference, hand presence/speed, CLIP novelty,
#                     hand contact (Shan et al.; scores computed on Kaggle). Offline top-k over the whole recording,
#                     which favours the baselines.

import random

import numpy as np

import config as C
from evaluation.recording import WINDOW_S

HEARTBEAT_WINDOWS = max(1, round(C.GATE_HEARTBEAT_S / WINDOW_S))


def gate(ks: list[int], score: dict[int, float], threshold: float, forced: set[int],
         heartbeat: int = HEARTBEAT_WINDOWS) -> dict[int, bool]:
    """ENGRAM's decision per window k (in order). heartbeat counts windows that exist, so camera-off time does not
    use up the heartbeat; `forced` (evaluation.recording.after_off) always calls."""
    out, since = {}, heartbeat
    for k in ks:
        call = k in forced or score.get(k, 0.0) >= threshold or since >= heartbeat
        out[k] = call
        since = 1 if call else since + 1
    return out


def top_k(ks: list[int], score: dict[int, float], n: int, forced: set[int] = frozenset()) -> dict[int, bool]:
    """The n best windows by score (ties: earlier first); `forced` windows are always in and count towards n."""
    chosen = set(k for k in forced if k in ks)
    rest = sorted((k for k in ks if k not in chosen), key=lambda k: (-score.get(k, 0.0), k))
    chosen |= set(rest[:max(0, n - len(chosen))])
    return {k: k in chosen for k in ks}


def uniform(ks: list[int], n: int) -> dict[int, bool]:
    """n of the existing windows, evenly spaced in order (as evaluation.benchmark._evenly)."""
    m = len(ks)
    pick = set(np.minimum(((np.arange(n) + 0.5) * m / n).astype(int), m - 1).tolist()) if n > 0 and m else set()
    return {k: i in pick for i, k in enumerate(ks)}


def random_pick(ks: list[int], n: int, seed: int, rec_id: str) -> dict[int, bool]:
    rng = random.Random(f"{seed}-{rec_id}")
    pick = set(rng.sample(ks, min(n, len(ks))))
    return {k: k in pick for k in ks}


# ── per-window signals from the perception store ──

def window_max(store: dict, stretches: list[tuple], per_frame: list[np.ndarray]) -> dict[int, float]:
    """{k: max over the window's frames} for per-frame values given per stretch."""
    out: dict[int, float] = {}
    for (idx, _), v in zip(stretches, per_frame):
        for k, x in zip((store["t"][idx] // WINDOW_S).astype(int), v):
            out[int(k)] = max(out.get(int(k), -np.inf), float(x))
    return out


def frame_difference(store: dict, stretches: list[tuple]) -> dict[int, float]:
    """Mean frame difference per window; the first frame of each stretch (no previous frame) is left out."""
    sums: dict[int, list] = {}
    for idx, _ in stretches:
        for j, i in enumerate(idx):
            if j == 0:
                continue
            sums.setdefault(int(store["t"][i] // WINDOW_S), []).append(float(store["fdiff"][i]))
    return {k: float(np.mean(v)) for k, v in sums.items()}


def hand_motion(store: dict, stretches: list[tuple]) -> dict[int, float]:
    """Mean over the window of the fastest visible hand's speed (modules.hoi_gate.window_motion), 0 without hands."""
    from modules.features import HAND_DIM
    per = []
    for _, f in stretches:
        v1 = np.linalg.norm(f[:, 43:45], axis=1) * (f[:, 0] > 0)
        v2 = np.linalg.norm(f[:, HAND_DIM + 43:HAND_DIM + 45], axis=1) * (f[:, HAND_DIM] > 0)
        per.append(np.maximum(v1, v2))
    sums: dict[int, list] = {}
    for (idx, _), v in zip(stretches, per):
        for k, x in zip((store["t"][idx] // WINDOW_S).astype(int), v):
            sums.setdefault(int(k), []).append(float(x))
    return {k: float(np.mean(v)) for k, v in sums.items()}


def clip_novelty(store: dict, ks: list[int]) -> dict[int, float]:
    """1 - cosine similarity of a window's CLIP vector with the previous existing window's (the first window and
    windows without a vector get 1: new scene)."""
    vec = {int(k): v / max(np.linalg.norm(v), 1e-8) for k, v in zip(store["win_k"], store["win_clip"])}
    out, prev = {}, None
    for k in ks:
        v = vec.get(k)
        out[k] = 1.0 if v is None or prev is None else float(1.0 - v @ prev)
        if v is not None:
            prev = v
    return out


def model_scores(model, stretches: list[tuple], store: dict, kind: str = "hoi") -> dict[int, float]:
    """Per-window max of a small model's frame score, the model run separately on each visible stretch (a fresh
    start after camera-off time, as live). kind="hoi": 1 - P(none) of HOI-TCN; kind="intake": max over intake
    heads of the intake detector (model/small_tcn.py)."""
    from model.train import predict_activity
    per = []
    for _, f in stretches:
        if kind == "hoi":
            p = predict_activity(model, f)
            per.append(1.0 - p[:, 0] if p.ndim == 2 else p)
        else:
            per.append(model.predict(f).max(axis=1))
    return window_max(store, stretches, per)
