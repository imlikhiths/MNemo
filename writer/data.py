# writer/data.py
# The training data of our own diary writer.
#
# Recordings: the 521 EPIC-KITCHENS training pieces (22 people, 60 s each), and about as many seconds of Charades-Ego
# first-person videos of the training people (homes, so that the writer keeps working outside kitchens): first every
# video with medicine, drinking or eating, then other videos at random. No validation or test person is used.
#
# The original Qwen first describes every window of these recordings (the "teacher" pass, evaluation/jobs.py), with the
# same prompt as the diary.

import csv
import os
import random

from evaluation.sets import charades_people

EPIC_SET = "epic_train_pieces"


def charades_recordings(ann_dir: str, seconds: float, seed: int = 0) -> list[dict]:
    """First-person videos of the Charades-Ego training people, about `seconds` long in total: every video with a
    medicine, drinking or eating label first, then others in a seeded random order. One recording per video."""
    from intake.charades import TRAIN_CSV
    from model.train_small import INTAKE_HEADS
    train_people, _, _, _, _ = charades_people(ann_dir)
    with open(os.path.join(ann_dir, TRAIN_CSV)) as f:
        rows = [r for r in csv.DictReader(f) if r["subject"] in set(train_people) and float(r["length"] or 0) > 0]
    codes = {c for v in INTAKE_HEADS.values() for c in v}
    intake = sorted((r for r in rows if codes & {a.split()[0] for a in (r["actions"] or "").split(";") if a}),
                    key=lambda r: r["id"])
    others = sorted((r for r in rows if r not in intake), key=lambda r: r["id"])
    random.Random(seed).shuffle(others)
    chosen, total = [], 0.0
    for r in intake + others:
        if total >= seconds:
            break
        chosen.append(r)
        total += float(r["length"])
    return [{"id": f"charades_train_{r['id']}", "dataset": "Charades-Ego", "person": r["subject"], "role": "train",
             "parts": [{"video": r["id"], "from_s": 0.0, "to_s": float(r["length"]), "at_s": 0.0}],
             "timeline_s": float(r["length"]), "camera_off_gaps": []} for r in sorted(chosen, key=lambda r: r["id"])]


def training_recordings(charades_ann: str = "data/charades_ann/CharadesEgo") -> list[dict]:
    from evaluation.jobs import load_set
    epic = load_set(EPIC_SET)
    return epic + charades_recordings(charades_ann, sum(p["length"] for p in epic))
