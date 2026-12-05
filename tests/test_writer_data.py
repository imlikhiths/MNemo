# The writer's training recordings: only training people, kitchens and homes about equally long.
import json
import os

from evaluation.sets import SETS_DIR, charades_people
from writer.data import training_recordings

ANN = "data/charades_ann/CharadesEgo"


def test_only_training_people_and_both_kinds_of_place_equally_long():
    recs = training_recordings(ANN)
    epic = [r for r in recs if r["dataset"] == "EPIC-KITCHENS-100"]
    homes = [r for r in recs if r["dataset"] == "Charades-Ego"]
    _, val_people, test_people, _, _ = charades_people(ANN)
    assert not {r["person"] for r in homes} & (set(val_people) | set(test_people))
    with open(os.path.join(SETS_DIR, "epic_sessions.json")) as f:
        held_out = {s["person"] for s in json.load(f)}           # validation and test kitchen people
    assert not {r["person"] for r in epic} & held_out
    kitchen_s, home_s = sum(r["length"] for r in epic), sum(r["timeline_s"] for r in homes)
    assert abs(home_s - kitchen_s) < 60                         # stops at the first video past the kitchen total
    assert len({r["id"] for r in homes}) == len(homes)
