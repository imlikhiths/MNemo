# evaluation/luck.py
# How many true moments do the same diary lines "find" by luck?
#
# A diary with more lines also matches more true actions by accident. So every "found" number is shown next to its LUCK
# LEVEL: the average score of the SAME lines moved to wrong times in the same recording (nine moves; a line pushed past
# the end comes back at the start). Only what is above the luck level counts as found.

import numpy as np

MOVES = 9
MIN_MOVE_S = 10.0


def moves(length_s: float) -> np.ndarray:
    """Nine moves spread over the recording, each at least 10 s (or a tenth of the recording) away from the right time."""
    m = max(MIN_MOVE_S, length_s / 10)
    if length_s < 2 * m:
        raise ValueError(f"a recording of {length_s:.0f} s is too short to have wrong times in it")
    return np.linspace(m, length_s - m, MOVES)


def moved(rows: list[dict], by_s: float, length_s: float) -> list[dict]:
    """The same diary lines, by_s seconds later (around the end of the recording)."""
    out = []
    for r in rows:
        t = (r["t"] + by_s) % length_s
        out.append(dict(r, t=t, t_end=t + r["t_end"] - r["t"]))
    return out


def luck_level(rows: list[dict], length_s: float, score) -> np.ndarray:
    """score(rows) → one number or several; here: their average over the wrong times."""
    return np.mean([np.atleast_1d(score(moved(rows, s, length_s))) for s in moves(length_s)], axis=0)


def gain(a: list[tuple[float, float]], b: list[tuple[float, float]] | None = None, n: int = 10_000,
         seed: int = 0) -> dict:
    """How much more than luck does system a find, or (with b) how much more above luck than system b?
    a, b: one (found, luck level) per recording, in the same order. The range is a 95% bootstrap over recordings."""
    d = np.array([f - k for f, k in a], float)
    if b is not None:
        assert len(a) == len(b), "the same recordings are needed for both systems"
        d = d - np.array([f - k for f, k in b], float)
    rng = np.random.default_rng(seed)
    sums = d[rng.integers(0, len(d), (n, len(d)))].sum(axis=1)
    low, high = np.percentile(sums, [2.5, 97.5])
    return {"gain": float(d.sum()), "low": float(low), "high": float(high), "recordings": len(d)}
