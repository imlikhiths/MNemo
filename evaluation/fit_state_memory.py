# evaluation/fit_state_memory.py
# Measures the two things modules/state_memory.py needs and tests it on people it has not seen.
#
#   python -m evaluation.fit_state_memory --diaries <folder with diaries/> --system states
#
#   habits   how long things stay open and how often they are opened, from the labels of the 22 EPIC training people.
#   tells    how much likelier a description ("opens", "open", "closes", "closed", nothing) is when the object is really
#            open, from the diaries of the validation people. To test it, each person is left out in turn.

import argparse
import json
import os
from collections import Counter, defaultdict

import numpy as np

import config as C
from evaluation.state_probes import DOORS, OBJECTS, SWITCHES, LastReport, believed, open_labels, probes, score
from modules.state_memory import PARAMS_FILE, StateMemory, group, said
from modules.vlm_logger import parse_output

ALL_DOORS = DOORS | {"drawer": "drawer", "cupboard": "cupboard", "door": "door"}
ALL_SWITCHES = SWITCHES | {"light": "light", "tv": "tv"} | {
    n: f"{o} power" for n, o in DOORS.items() if o in ("oven", "microwave", "dishwasher", "washing machine")}
SAYS = ("opens", "closes", "open", "closed", "nothing")
# Whether a stove, a light or a running machine is on can hardly be seen in the picture, so only actions count.
POWER = {"opens": 20.0, "closes": 0.05, "open": 1.0, "closed": 1.0, "nothing": 1.0}


def habits(epic_ann: str, people: set[str]) -> dict:
    """{object: {"open_s": seconds it stays open on average, "per_hour": openings per hour}}."""
    labels = open_labels(epic_ann, ALL_DOORS, ALL_SWITCHES)
    labels = {v: d for v, d in labels.items() if v.split("_")[0] in people}
    hours = sum(video_hours(epic_ann, people).values())
    out = {}
    for key in (*ALL_DOORS.values(), *ALL_SWITCHES.values()):
        seqs = [d[key] for d in labels.values() if key in d]
        stay = [b[0] - a[0] for s in seqs for a, b in zip(s, s[1:]) if a[2] and not b[2]]
        n = sum(a[2] for s in seqs for a in s)
        if len(stay) < 3:                                                   # seen too rarely: a cautious guess
            stay = [600.0] if key in ALL_SWITCHES.values() else [10.0]
        stay = np.clip(stay, 2, np.percentile(stay, 95))                    # one forgotten label must not count for an hour
        out[key] = {"open_s": round(float(np.mean(stay)), 1), "per_hour": round(max(n, 1) / hours, 2)}
    return out


def video_hours(epic_ann: str, people: set[str]) -> dict[str, float]:
    import csv
    from evaluation.truth import _hms
    out: dict[str, float] = defaultdict(float)
    with open(os.path.join(epic_ann, "EPIC_100_train.csv")) as f:
        for r in csv.DictReader(f):
            if r["participant_id"] in people:
                out[r["video_id"]] = max(out[r["video_id"]], _hms(r["stop_timestamp"]) / 3600)
    return out


def tells(data: list[tuple]) -> dict:
    """data: [(person, windows, probes)] → {group: {what is said: times likelier when the object is open}}. Rare cases lean
    on the other group's numbers."""
    n = {g: {True: Counter(), False: Counter()} for g in ("door", "tap")}
    for _, windows, ask in data:
        says = {round(w["t"] + w["seconds"]): said(parse_output(w["text"])) for w in windows if w.get("text")}
        for key, t, is_open in ask:
            if group(key) in n and round(t) in says:
                n[group(key)][is_open][says[round(t)].get(key, "nothing")] += 1
    both = {o: n["door"][o] + n["tap"][o] for o in (True, False)}

    def share(g, o, what):
        prior = (both[o][what] + 0.5) / (both[o].total() + 0.5 * len(SAYS))
        return (n[g][o][what] + 5 * prior) / (n[g][o].total() + 5)
    return {g: {w: round(share(g, True, w) / share(g, False, w), 3) for w in SAYS} for g in n} | {"power": POWER}


def load(root: str, system: str, epic_ann: str) -> list[tuple]:
    from model.train_small import _rec_meta
    labels, out = open_labels(epic_ann), []
    folder = os.path.join(root, "diaries", system)
    for f in sorted(os.listdir(folder)):
        with open(os.path.join(folder, f)) as fh:
            d = json.load(fh)
        rec = _rec_meta(d["job"]["rec"])
        if rec.dataset == "EPIC-KITCHENS-100":
            out.append((rec.person, d["windows"], probes(rec, labels)))
    return out


def compare(data: list[tuple], h: dict) -> dict[str, np.ndarray]:
    """{memory: probability at every probe}; the new memory never learned from the person it is tested on."""
    out = defaultdict(list)
    for person, windows, ask in data:
        new = StateMemory({"habits": h, "tells": tells([d for d in data if d[0] != person])})
        out["probability memory"].append(believed(windows, new, ask))
        out["last report counts (the old memory)"].append(believed(windows, LastReport(), ask))
        out["last action line (captions)"].append(believed(windows, LastReport(states=False), ask))
    return {k: np.concatenate(v) for k, v in out.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--diaries", required=True)
    ap.add_argument("--system", required=True)
    ap.add_argument("--epic-ann", default="data/demo")
    ap.add_argument("--save", action="store_true", help=f"write {os.path.relpath(PARAMS_FILE, C.ROOT)}")
    a = ap.parse_args()
    from evaluation.jobs import load_set
    people = {p["person"] for p in load_set("epic_train_pieces")}
    h = habits(a.epic_ann, people)
    data = load(a.diaries, a.system, a.epic_ann)
    ask = [x for _, _, q in data for x in q]
    is_open = np.array([o for _, _, o in ask])
    for name, p in compare(data, h).items():
        for g in ("door", "tap", "power", None):
            m = np.array([g is None or group(k) == g for k, _, _ in ask])
            s = score(is_open[m], p[m], 0.2)
            print(f"{name:38s} {g or 'all':6s}", {k: round(v, 2) for k, v in s.items()})
    if a.save:
        with open(PARAMS_FILE, "w") as f:
            json.dump({"habits": h, "tells": tells(data)}, f, indent=1)
            f.write("\n")


if __name__ == "__main__":
    main()
