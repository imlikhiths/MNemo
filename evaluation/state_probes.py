# evaluation/state_probes.py
# PE2: is the fridge (freezer, oven, microwave, dishwasher, washing machine) open, is the tap on, at time t?
#
# Truth (EPIC-KITCHENS-100): "open X" / "close X" and "turn-on tap" / "turn-off tap" segments; the state changes at
# the END of the segment. Drawers and cupboards are left out (a kitchen has many of each).
# Probes: every `step` seconds from the end of the object's first annotated change; none within 2 s of a change,
# in a "not scored" stretch or in camera-off time.
# Belief of a system at time t: its last report about the object before t. Reports are
#   - STATE lines of described windows (state memory systems; time = the window's end), and
#   - opens / closes / turns on / turns off rows of the diary (every system; time = the row's end).
# Captions have no STATE lines, so their belief comes from their action rows only. No report yet = no belief,
# which counts as wrong.

import numpy as np

from evaluation.truth import Event
from modules.vlm_logger import canon_state, parse_output

DOOR_NOUNS = {"fridge": "fridge", "freezer": "freezer", "oven": "oven", "microwave": "microwave",
              "dishwasher": "dishwasher", "machine:washing": "washing machine"}
STATE_KEYS = tuple(DOOR_NOUNS.values()) + ("tap",)
VERB_STATE = {"open": "open", "close": "closed", "turn-on": "on", "turn-off": "off"}
ROW_STATE = {"opens": "open", "closes": "closed", "turns on": "on", "turns off": "off"}


def truth_changes(events: list[Event]) -> dict[str, list[tuple[float, str]]]:
    """{object key: [(time of change, new state)]} from EPIC events."""
    out: dict[str, list] = {}
    for e in events:
        st = VERB_STATE.get(e.verb)
        if st is None:
            continue
        if st in ("open", "closed") and e.noun in DOOR_NOUNS:
            key = DOOR_NOUNS[e.noun]
        elif st in ("on", "off") and e.noun == "tap":
            key = "tap"
        else:
            continue
        out.setdefault(key, []).append((e.end, st))
    return {k: sorted(v) for k, v in out.items()}


def probes(rec, changes: dict, step: float, margin: float = 2.0) -> list[tuple[str, float, str]]:
    """[(object, t, true state)]."""
    off = rec.off_intervals()
    out = []
    for key, ch in changes.items():
        times = [c[0] for c in ch]
        t = times[0] + step
        while t < rec.timeline_s:
            ok = (all(abs(t - c) > margin for c in times)
                  and not any(a <= t < b for a, b in list(rec.not_scored) + off))
            if ok:
                state = [s for c, s in ch if c <= t][-1]
                out.append((key, t, state))
            t += step
    return out


def reports(windows: list[dict], rows: list[dict]) -> dict[str, list[tuple[float, str]]]:
    """{object key: [(time, state)]} from a system's STATE lines and its open/close/on/off rows."""
    out: dict[str, list] = {}
    for w in windows:
        if not w.get("called") or not w.get("text"):
            continue
        for s in parse_output(w["text"])["states"]:
            c = canon_state(s.get("object"), s.get("state"))
            if c:
                out.setdefault(c[0], []).append((w["t"] + w["seconds"], c[1]))
    for r in rows:
        st = ROW_STATE.get((r.get("verb") or "").lower())
        c = canon_state(r.get("object"), st) if st else None
        if c:
            out.setdefault(c[0], []).append((r["t_end"], c[1]))
    return {k: sorted(v) for k, v in out.items()}


def belief(rep: dict, key: str, t: float) -> str | None:
    prev = [s for when, s in rep.get(key, []) if when <= t]
    return prev[-1] if prev else None


def state_scores(probe_list: list[tuple], rep: dict) -> dict:
    """Balanced accuracy over the two states of each object family (open/closed, on/off) pooled; a missing belief
    is wrong. Also the false-'closed' rate: belief closed (or off) while truly open (or on)."""
    hit = {"open": [0, 0], "closed": [0, 0], "on": [0, 0], "off": [0, 0]}
    false_closed = [0, 0]
    for key, t, st in probe_list:
        b = belief(rep, key, t)
        hit[st][0] += b == st
        hit[st][1] += 1
        if st in ("open", "on"):
            false_closed[0] += b in ("closed", "off")
            false_closed[1] += 1
    active = [h[0] / h[1] for s, h in hit.items() if h[1]]
    pos = [hit["open"][0] + hit["on"][0], hit["open"][1] + hit["on"][1]]
    neg = [hit["closed"][0] + hit["off"][0], hit["closed"][1] + hit["off"][1]]
    bal = np.mean([pos[0] / pos[1], neg[0] / neg[1]]) if pos[1] and neg[1] else float("nan")
    return {"probes": len(probe_list), "balanced_accuracy": float(bal),
            "recall_open_on": pos[0] / pos[1] if pos[1] else None, "recall_closed_off": neg[0] / neg[1] if neg[1] else None,
            "false_closed": false_closed[0] / false_closed[1] if false_closed[1] else None,
            "per_state": {s: h for s, h in hit.items() if h[1]}, "mean_state_recall": float(np.mean(active))}
