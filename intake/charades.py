# intake/charades.py
# Charades-Ego (Sigurdsson et al. 2018): first-person videos filmed by people in their own homes, about 30 s each,
# with time-stamped actions. Non-commercial licence (research / teaching only).
#   drink  c106 Drinking from a cup/glass/bottle
#   eat    c156 Someone is eating something, c065 Eating a sandwich
# Splits are by PERSON: train / val from the official train list (val = 15% of its people), test = the official
# test list minus anyone also in train. So every test number is on people the model never saw.
# Videos without drinking or eating are kept as negatives (people walk, tidy, use phones, ... in the same homes).

import csv
import random
from collections import defaultdict

import numpy as np

CODES = {"c106": "drink", "c156": "eat", "c065": "eat"}
TRAIN_CSV = "CharadesEgo_v1_train_only1st.csv"
TEST_CSV = "CharadesEgo_v1_test_only1st.csv"


def read_csv(path: str) -> list[dict]:
    """[{"id", "subject", "scene", "length", "segments": [(start, end, "drink" | "eat")]}]"""
    out = []
    with open(path) as f:
        for r in csv.DictReader(f):
            segs = []
            for a in (r["actions"] or "").split(";"):
                parts = a.split()
                if len(parts) == 3 and parts[0] in CODES:
                    s, e = float(parts[1]), float(parts[2])
                    if e > s:
                        segs.append((s, e, CODES[parts[0]]))
            out.append({"id": r["id"], "subject": r["subject"], "scene": r["scene"],
                        "length": float(r["length"] or 0), "segments": sorted(segs)})
    return out


def people_split(subjects, val_fraction: float, rng: random.Random) -> tuple[list[str], list[str]]:
    """(train people, val people) of the official train list: a shuffled val_fraction of its people is val.
    The evaluation sets (evaluation/sets.py) call this with random.Random(0), like plan() with seed 0."""
    people = sorted(subjects)
    rng.shuffle(people)
    n_val = max(1, round(val_fraction * len(people)))
    return sorted(people[n_val:]), sorted(people[:n_val])


def plan(ann_dir: str, negatives: float = 0.6, val_fraction: float = 0.15, seed: int = 0) -> list[dict]:
    """The videos to extract, each with "split" in train / val / test. All videos with drinking or eating, plus
    negatives = this fraction of their number (per split), drawn at random."""
    rng = random.Random(seed)
    train = read_csv(f"{ann_dir}/{TRAIN_CSV}")
    test = read_csv(f"{ann_dir}/{TEST_CSV}")
    train_people, val_list = people_split({v["subject"] for v in train}, val_fraction, rng)
    val_people = set(val_list)
    test = [v for v in test if v["subject"] not in set(train_people) | val_people]   # unseen people only
    chosen = []
    for split, vids in (("train", [v for v in train if v["subject"] not in val_people]),
                        ("val", [v for v in train if v["subject"] in val_people]), ("test", test)):
        pos = [v for v in vids if v["segments"]]
        neg = [v for v in vids if not v["segments"]]
        rng.shuffle(neg)
        for v in pos + neg[:round(negatives * len(pos))]:
            chosen.append(dict(v, split=split))
    return chosen


def frame_labels(times: np.ndarray, segments: list[tuple]) -> np.ndarray:
    """(T, 2) 0/1 per frame: [drinking, eating]. Both can be on (eating a sandwich while holding a drink)."""
    y = np.zeros((len(times), 2), np.float32)
    for s, e, kind in segments:
        y[(times >= s) & (times <= e), 0 if kind == "drink" else 1] = 1.0
    return y


def summary(videos: list[dict]) -> str:
    c = defaultdict(lambda: defaultdict(int))
    for v in videos:
        c[v["split"]]["videos"] += 1
        c[v["split"]]["people"] = 0
        for *_, k in v["segments"]:
            c[v["split"]][k] += 1
    people = defaultdict(set)
    for v in videos:
        people[v["split"]].add(v["subject"])
    return " | ".join(f"{s}: {c[s]['videos']} videos, {len(people[s])} people, {c[s]['drink']} drink, "
                      f"{c[s]['eat']} eat" for s in ("train", "val", "test"))
