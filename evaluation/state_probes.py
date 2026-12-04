# evaluation/state_probes.py
# PE2: does a system know what is open or switched on?
#
# Truth (EPIC-KITCHENS-100): the "open fridge" / "close fridge" and "turn-on tap" / "turn-off tap" labels of the whole
# video. Many closings have no label (113 of 605 fridge openings are followed by another opening), so only the stretches
# that the order of the labels leaves no doubt about are used. Drawers and cupboards are left out: a kitchen has many.
# Probes: the end of every 4-second window with footage, where the truth is known.
# A memory is anything with update(t, parsed) and chance(object, t), see modules/state_memory.py.

import csv
import os
from collections import defaultdict

import numpy as np

from evaluation.recording import WINDOW_S, Recording
from evaluation.truth import _hms
from modules.state_memory import said
from modules.vlm_logger import parse_output

DOORS = {"fridge": "fridge", "freezer": "freezer", "oven": "oven", "microwave": "microwave",
         "dishwasher": "dishwasher", "machine:washing": "washing machine"}
SWITCHES = {"tap": "tap", "hob": "stove"}
OBJECTS = (*DOORS.values(), *SWITCHES.values())


def open_labels(epic_ann: str, doors: dict = DOORS, switches: dict = SWITCHES) -> dict[str, dict[str, list]]:
    """{video: {object: [(start, stop, opens or turns on?)]}} from the EPIC annotations, in time order."""
    def names(what):
        with open(os.path.join(epic_ann, f"EPIC_100_{what}_classes.csv")) as f:
            return {r["id"]: r["key"] for r in csv.DictReader(f)}
    verbs, nouns = names("verb"), names("noun")
    out: dict = defaultdict(lambda: defaultdict(list))
    with open(os.path.join(epic_ann, "EPIC_100_train.csv")) as f:
        for r in csv.DictReader(f):
            verb, noun = verbs[r["verb_class"]], nouns[r["noun_class"]]
            key = (doors.get(noun) if verb in ("open", "close") else
                   switches.get(noun) if verb in ("turn-on", "turn-off") else None)
            if key:
                out[r["video_id"]][key].append((_hms(r["start_timestamp"]), _hms(r["stop_timestamp"]),
                                                verb in ("open", "turn-on")))
    return {v: {k: sorted(x) for k, x in d.items()} for v, d in out.items()}


def sure_stretches(labels: list[tuple[float, float, bool]]) -> list[tuple[float, float, bool]]:
    """[(from, to, open?)]: open between an opening and the closing that follows it, closed between a closing and the next
    opening, before a first opening and after a last closing. Two openings in a row: unknown in between."""
    if not labels:
        return []
    out = [(0.0, labels[0][0], False)] if labels[0][2] else []
    out += [(a[1], b[0], a[2]) for a, b in zip(labels, labels[1:]) if a[2] != b[2]]
    return out + ([] if labels[-1][2] else [(labels[-1][1], float("inf"), False)])


def probes(rec: Recording, labels: dict) -> list[tuple[str, float, bool]]:
    """[(object, session time, open or on?)] at the ends of the windows with footage."""
    out = []
    for p in rec.visible:
        known = {k: sure_stretches(v) for k, v in labels.get(p.video, {}).items()}
        for i in range(int(p.at // WINDOW_S), int((p.at + p.length) // WINDOW_S)):
            t = (i + 1) * WINDOW_S
            if any(a < t and t - WINDOW_S < b for a, b in rec.not_scored):
                continue
            video_t = t - p.at + p.file_from + p.offset
            out += [(k, t, s) for k, stretches in known.items() for a, b, s in stretches if a <= video_t <= b]
    return sorted(out, key=lambda x: (x[1], x[0]))


class LastReport:
    """An object stays as last reported, for ever. states=False: by the diary's action lines alone (captions)."""

    def __init__(self, states: bool = True):
        self.states, self.last = states, {}

    def update(self, t: float, parsed: dict):
        self.last.update({k: what in ("opens", "open") for k, what in said(parsed).items()
                          if self.states or what in ("opens", "closes")})

    def chance(self, key: str, t: float) -> float:
        return float(self.last.get(key, False))                            # never mentioned: closed or off


def believed(windows: list[dict], memory, ask: list[tuple[str, float, bool]]) -> np.ndarray:
    """The memory's probability at every probe, with what it has been told by then."""
    told = sorted((w["t"] + w["seconds"], w["text"]) for w in windows if w.get("text"))
    out, i = [], 0
    for key, t, _ in ask:
        while i < len(told) and told[i][0] <= t + 0.5:                      # a window's last frame is just before its end
            memory.update(told[i][0], parse_output(told[i][1]))
            i += 1
        out.append(memory.chance(key, t))
    return np.array(out)


def score(is_open: np.ndarray, p: np.ndarray, threshold: float = 0.5) -> dict:
    """balanced: the mean of the share of open moments called open and the share of closed moments called closed (0.5 =
    guessing). ranking: how often an open moment gets a higher probability than a closed one (0.5 = guessing)."""
    is_open = np.asarray(is_open, bool)
    a, b = p[is_open], p[~is_open]
    if not len(a) or not len(b):
        return {"open": len(a), "closed": len(b)}
    open_found, closed_found = float(np.mean(a >= threshold)), float(np.mean(b < threshold))
    return {"open": len(a), "closed": len(b), "balanced": (open_found + closed_found) / 2, "open_found": open_found,
            "closed_found": closed_found, "ranking": float(np.mean((a[:, None] > b) + 0.5 * (a[:, None] == b)))}
