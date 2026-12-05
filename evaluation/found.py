# evaluation/found.py
# What did a diary find? One function for every comparison: the prompt test, the validation run, the choice of moments and
# the final tests.
#
#   actions    labelled kitchen actions (same EPIC verb class and noun class, at most 2 s away)
#   changes    the open / close / turn-on / turn-off actions among them
#   medicine, drink, eat    labelled moments with a diary line about the same thing, at most 2 s away
#
# Every number comes with its LUCK LEVEL: what the same lines find at nine wrong times (evaluation/luck.py).
# Whether a line and a label mean the same does not depend on time, so it is worked out once per recording (Matches).
# Any part of the lines can then be scored in a moment, which is how the rules that choose moments are compared.

import os
from dataclasses import dataclass, field

import numpy as np

from evaluation.log_accuracy import STATE_VERBS, TOL_S, EpicVocab, load_truth
from evaluation.luck import moves
from evaluation.recording import load_recording
from evaluation.truth import charades_events
from query.coverage_qa import INTAKE_WORDS
from query.llm_qa import norm_tokens

EPIC_KINDS, KINDS = ("actions", "changes"), ("actions", "changes", *INTAKE_WORDS)


@dataclass
class Found:
    """How many labelled moments were found, how many the same lines find by luck, and how many there are."""
    found: int = 0
    luck: float = 0.0
    labelled: int = 0

    def __add__(self, other: "Found") -> "Found":
        return Found(self.found + other.found, self.luck + other.luck, self.labelled + other.labelled)

    @property
    def above_luck(self) -> float:
        return self.found - self.luck

    def __str__(self) -> str:
        return f"{self.found}/{self.labelled} ({self.luck:.0f})"


@dataclass
class Matches:
    """hits[kind][m, e, l]: would line l find labelled moment e, with all lines moved by m? m = 0 is the right time."""
    hits: dict[str, np.ndarray] = field(default_factory=dict)

    def found(self, use=slice(None)) -> dict[str, Found]:
        """use: which of the lines the diary has (default: all of them)."""
        out = {}
        for kind, h in self.hits.items():
            n = h[:, :, use].any(axis=2).sum(axis=1)
            out[kind] = Found(int(n[0]), float(n[1:].mean()), h.shape[1])
        return out

    def right_lines(self, kind: str = "actions") -> np.ndarray:
        """For each line: does it match a labelled moment?"""
        return self.hits[kind][0].any(axis=0)


def length_s(entry: dict) -> float:
    return entry["timeline_s"] if "parts" in entry else entry["length"]


class Labels:
    """The labels of the recordings in evaluation/sets, read once."""

    def __init__(self, epic_ann: str = "data/demo", charades_ann: str = "data/charades_ann/CharadesEgo"):
        self.epic_csv, self.charades_ann = os.path.join(epic_ann, "EPIC_100_train.csv"), charades_ann
        self.vocab = EpicVocab(os.path.join(epic_ann, "EPIC_100_verb_classes.csv"),
                               os.path.join(epic_ann, "EPIC_100_noun_classes.csv"))
        self._cache: dict[str, list] = {}

    def moments(self, entry: dict) -> list[tuple[float, float, object]]:
        """[(start, end, what)] in seconds since the start of the recording."""
        key = entry.get("id") or entry["name"]
        if key not in self._cache:
            self._cache[key] = self._epic(entry) if entry["dataset"] == "EPIC-KITCHENS-100" else self._charades(entry)
        return self._cache[key]

    def _epic(self, entry: dict) -> list:
        pieces = ([(p["video"], p["from_s"], p["to_s"] - p["from_s"], p["at_s"]) for p in entry["parts"]]
                  if "parts" in entry else [(entry["video"], entry["start"], entry["length"], 0.0)])
        out = [(g["start"] + at, g["stop"] + at, g) for video, start, length, at in pieces
               for g in load_truth(self.epic_csv, video, start, length)]
        used_before = entry.get("not_scored") or []
        return [m for m in out if not any(m[0] < b and a < m[1] for a, b in used_before)]

    def _charades(self, entry: dict) -> list:
            return [(e.start, e.end, e.kind) for e in charades_events(load_recording(entry), self.charades_ann) if e.kind]

    def match(self, entry: dict, rows: list[dict]) -> Matches:
        """rows: diary lines with t, t_end (seconds), verb and object."""
        L, moments = length_s(entry), self.moments(entry)
        t = np.array([r["t"] for r in rows], float)
        dur = np.array([r["t_end"] - r["t"] for r in rows], float)
        start = np.stack([t] + [(t + s) % L for s in moves(L)])                                  # (moves, lines)
        epic = entry["dataset"] == "EPIC-KITCHENS-100"
        means = [(self.vocab.verb_class(r.get("verb")), self.vocab.noun_classes(r.get("object"))) if epic else
                 norm_tokens(f"{r.get('verb') or ''} {r.get('object') or ''}") for r in rows]
        hits: dict[str, list] = {k: [] for k in (EPIC_KINDS if epic else INTAKE_WORDS)}
        for a, b, what in moments:
            if epic:
                same = [v == what["verb_class"] and bool(n & what["nouns"]) for v, n in means]
            else:
                same = [bool(tokens & INTAKE_WORDS[what]) for tokens in means]
            hit = np.array(same, bool) & (start - TOL_S <= b) & (start + dur + TOL_S >= a)
            for kind in (("actions", "changes") if epic and self.vocab.verb_key[what["verb_class"]] in STATE_VERBS
                         else ("actions",) if epic else (what,)):
                hits[kind].append(hit)
        return Matches({k: np.stack(h, axis=1) if h else np.zeros((len(start), 0, len(rows)), bool)
                        for k, h in hits.items()})


def total(per_recording: list[dict[str, Found]]) -> dict[str, Found]:
    """Added up over recordings, per kind. Kinds without any labelled recording are left out."""
    out: dict[str, Found] = {}
    for d in per_recording:
        for k, f in d.items():
            out[k] = out.get(k, Found()) + f
    return out
