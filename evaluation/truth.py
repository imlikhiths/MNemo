# evaluation/truth.py
# Annotated events of a recording in SESSION time (evaluation/recording.py), from the dataset annotations only:
#   EPIC-KITCHENS-100   every narrated action: verb class + noun class (EPIC_100_train.csv)
#   Charades-Ego        the actions of each video (CharadesEgo_v1_*_only1st.csv): codes c000-c156
#   ADL                 activity segments (ADL_annotations/action_annotation/P_XX.txt): labels 1-32
# Intake kinds (analysis plan, section 4):
#   medicine  ADL 21 "taking pills"; Charades c129 "Taking/consuming some medicine"
#   drink     ADL 14 / 15 / 31 (water from a bottle, from the tap, coffee or tea); Charades c106; EPIC verb drink
#   eat       ADL 18 "eating food/snack"; Charades c156, c065; EPIC verb eat

import csv
import os
from dataclasses import dataclass

from evaluation.recording import Recording

ADL_KIND = {21: "medicine", 14: "drink", 15: "drink", 31: "drink", 18: "eat"}
CHARADES_KIND = {"c129": "medicine", "c106": "drink", "c156": "eat", "c065": "eat"}
EPIC_KIND = {"drink": "drink", "eat": "eat"}


@dataclass
class Event:
    start: float              # session seconds
    end: float
    verb: str                 # EPIC verb class key, Charades code, or ADL label number (as text)
    noun: str | None          # EPIC noun class key
    kind: str | None          # intake kind or None
    label: str                # the raw annotation text
    scored: bool = True       # False when it touches a "not scored" stretch (EPIC minutes used before the plan)

    def visible(self, rec: Recording) -> float:
        """Seconds of this event inside footage that is shown (rec with or without camera-off blocks)."""
        return sum(max(0.0, min(self.end, p.at + p.length) - max(self.start, p.at)) for p in rec.visible)

    def observable(self, rec: Recording) -> bool:
        """Could the system have seen it? At least 2 s, or half of a shorter event, is shown."""
        return self.visible(rec) >= min(2.0, 0.5 * max(self.end - self.start, 1e-3))


def _hms(s: str) -> float:
    parts = [float(x) for x in s.split(":")]
    out = 0.0
    for x in parts:
        out = out * 60 + x
    return out


def _place(rec: Recording, video: str, v0: float, v1: float) -> tuple[float, float] | None:
    """Video times → session times; an event cut by the end (or start) of a part is clamped to the part."""
    for p in rec.parts:
        if p.video != video:
            continue
        lo, hi = p.offset + p.file_from, p.offset + p.file_to
        if v1 <= lo or v0 >= hi:
            continue
        return p.session_time(max(v0, lo)), p.session_time(min(v1, hi))
    return None


def event_id(rec: Recording, e: Event) -> str:
    """The name people's judgements are stored under (evaluation/human/)."""
    return f"{rec.id}/{e.kind}/{e.start:.1f}"


def _one_per_act(events: list[Event]) -> list[Event]:
    """Overlapping events of the same intake kind in one video are one event. Charades-Ego labels many meals twice
    ("eating something" and "eating a sandwich")."""
    out, last = [], {}
    for e in sorted(events, key=lambda e: (e.start, e.end)):
        same = last.get(e.kind) if e.kind else None
        if same and e.start < same.end:
            same.end = max(same.end, e.end)
            same.label += "; " + e.label
            continue
        out.append(e)
        last[e.kind] = e
    return out


def _mark_scored(rec: Recording, events: list[Event]) -> list[Event]:
    for e in events:
        e.scored = not any(e.start < b and a < e.end for a, b in rec.not_scored)
    return sorted(events, key=lambda e: (e.start, e.end))


def epic_events(rec: Recording, epic_dir: str) -> list[Event]:
    with open(os.path.join(epic_dir, "EPIC_100_verb_classes.csv")) as f:
        vkey = {int(r["id"]): r["key"] for r in csv.DictReader(f)}
    with open(os.path.join(epic_dir, "EPIC_100_noun_classes.csv")) as f:
        nkey = {int(r["id"]): r["key"] for r in csv.DictReader(f)}
    videos = {p.video for p in rec.parts}
    out = []
    with open(os.path.join(epic_dir, "EPIC_100_train.csv")) as f:
        for r in csv.DictReader(f):
            if r["video_id"] not in videos:
                continue
            span = _place(rec, r["video_id"], _hms(r["start_timestamp"]), _hms(r["stop_timestamp"]))
            if span is None:
                continue
            verb, noun = vkey[int(r["verb_class"])], nkey[int(r["noun_class"])]
            out.append(Event(span[0], span[1], verb, noun, EPIC_KIND.get(verb), r["narration"]))
    return _mark_scored(rec, out)


def charades_events(rec: Recording, ann_dir: str) -> list[Event]:
    videos = {p.video for p in rec.parts}
    out = []
    for name in ("CharadesEgo_v1_train_only1st.csv", "CharadesEgo_v1_test_only1st.csv"):
        with open(os.path.join(ann_dir, name)) as f:
            for r in csv.DictReader(f):
                if r["id"] not in videos:
                    continue
                acts = []
                for a in (r["actions"] or "").split(";"):
                    bits = a.split()
                    if len(bits) != 3:
                        continue
                    code, s, e = bits[0], float(bits[1]), float(bits[2])
                    span = _place(rec, r["id"], s, e) if e > s else None
                    if span:
                        acts.append(Event(span[0], span[1], code, None, CHARADES_KIND.get(code), a))
                out += _one_per_act(acts)
    return _mark_scored(rec, out)


def adl_events(rec: Recording, adl_ann_dir: str) -> list[Event]:
    out = []
    video = rec.parts[0].video                                    # "P_01"
    with open(os.path.join(adl_ann_dir, "action_annotation", f"{video}.txt"), errors="replace") as f:
        for line in f:
            bits = line.split()
            if len(bits) < 3:
                continue
            try:
                s, e, lab = _hms(bits[0]), _hms(bits[1]), int(bits[2])
            except ValueError:
                continue
            span = _place(rec, video, s, e) if e > s else None
            if span:
                out.append(Event(span[0], span[1], str(lab), None, ADL_KIND.get(lab), line.strip()))
    return _mark_scored(rec, _one_per_act(out))


def events_for(rec: Recording, roots: dict) -> list[Event]:
    """roots: {"epic_ann": folder with the EPIC CSVs, "charades_ann": ..., "adl_ann": ADL_annotations folder}."""
    if rec.dataset == "EPIC-KITCHENS-100":
        return epic_events(rec, roots["epic_ann"])
    if rec.dataset == "Charades-Ego":
        return charades_events(rec, roots["charades_ann"])
    if rec.dataset == "ADL":
        return adl_events(rec, roots["adl_ann"])
    raise ValueError(rec.dataset)
