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
from evaluation.recording import load_recording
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


def thresholds(keys: list[str], is_open: np.ndarray, p: np.ndarray) -> dict[str, float]:
    """For each group of objects, the probability from which the memory says "open": the one that tells open from closed
    best on these probes (balanced accuracy; a tie goes to the lower one)."""
    out = {}
    for g in ("door", "tap", "power"):
        m = np.array([group(k) == g for k in keys])
        if not m.any() or is_open[m].all() or not is_open[m].any():
            out[g] = 0.5
            continue
        cand = np.unique(np.round(p[m], 3))
        best = max(cand, key=lambda x: (round(score(is_open[m], p[m], x)["balanced"], 6), -x))
        out[g] = float(best)
    return out


def load(root: str, system: str, epic_ann: str) -> list[tuple]:
    labels, out = open_labels(epic_ann), []
    folder = os.path.join(root, "diaries", system)
    for f in sorted(os.listdir(folder)):
        with open(os.path.join(folder, f)) as fh:
            d = json.load(fh)
        rec = load_recording(d["job"]["rec"])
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


def evaluate(root: str, system: str, epic_ann: str) -> dict:
    """The whole test of A0.7 on one system's diaries: habits from the EPIC training people's labels, tells refitted on
    these diaries (each person left out in turn), thresholds chosen on these probes. → {"habits", "data", "thresholds",
    "scores": {memory: {"door" | "tap" | "power" | "all": score}}}."""
    from evaluation.jobs import load_set
    people = {p["person"] for p in load_set("epic_train_pieces")}
    h = habits(epic_ann, people)
    data = load(root, system, epic_ann)
    ask = [x for _, _, q in data for x in q]
    keys, is_open = [k for k, _, _ in ask], np.array([o for _, _, o in ask])
    found = compare(data, h)
    th = thresholds(keys, is_open, found["probability memory"])
    out = {}
    for name, p in found.items():
        cut = np.array([th[group(k)] for k in keys]) if name == "probability memory" else 0.5
        for g in ("door", "tap", "power", None):
            m = np.array([g is None or group(k) == g for k in keys])
            s = score(is_open[m], np.where(p >= cut, 1.0, 0.0)[m], 0.5)
            s["ranking"] = score(is_open[m], p[m])["ranking"]
            out.setdefault(name, {})[g or "all"] = s
    return {"habits": h, "data": data, "thresholds": th, "scores": out}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--diaries", required=True)
    ap.add_argument("--system", required=True)
    ap.add_argument("--epic-ann", default="data/demo")
    ap.add_argument("--save", action="store_true", help=f"write {os.path.relpath(PARAMS_FILE, C.ROOT)}")
    a = ap.parse_args()
    r = evaluate(a.diaries, a.system, a.epic_ann)
    print("thresholds chosen on these probes:", r["thresholds"])
    for name, groups in r["scores"].items():
        for g, s in groups.items():
            print(f"{name:38s} {g:6s}", {k: round(v, 2) for k, v in s.items()})
    if a.save:
        with open(PARAMS_FILE, "w") as f:
            json.dump({"habits": r["habits"], "tells": tells(r["data"]), "thresholds": r["thresholds"]}, f, indent=1)
            f.write("\n")


if __name__ == "__main__":
    main()
