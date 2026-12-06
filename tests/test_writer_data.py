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


# ── what the writer should write (evaluation plan, A0.8) ──

from evaluation.found import Labels                                    # noqa: E402
from writer.data import Writer, last_states, overlaps, short_place      # noqa: E402

_LABELS = Labels()
_W = Writer(_LABELS)


def _epic(verb, noun, narration, place=None, a=1.0, b=2.0):
    v, n = _LABELS.vocab.verb_class(verb), next(iter(_LABELS.vocab.noun_classes(noun)))
    order = [n] + ([next(iter(_LABELS.vocab.noun_classes(place)))] if place else [])
    return a, b, {"verb_class": v, "noun_class": n, "narration": narration, "verb": verb, "noun_order": order}


def test_a_short_action_across_a_window_border_is_still_in_one_window():
    assert overlaps(3.6, 4.4, 0.0, 4.0) and overlaps(3.6, 4.4, 4.0, 4.0)       # exactly half in each: both
    assert overlaps(3.7, 4.4, 4.0, 4.0) and not overlaps(3.7, 4.4, 0.0, 4.0)   # most of it in the second
    assert overlaps(0.0, 10.0, 9.0, 4.0)                                       # long actions: 1 s is enough
    assert not overlaps(0.0, 4.5, 4.0, 4.0)                                     # half a second of a long one is not


def test_state_lines_keep_the_last_frame_of_known_things_only():
    text = "PLACE: kitchen\nSTATE: drawer = open\nSTATE: mirror = open\nDID: picks up | cup | -\nSTATE: drawer = closed"
    assert last_states(text) == ["STATE: drawer = closed"]


def test_where_must_be_a_short_place():
    assert short_place("kitchen counter") == "kitchen counter"
    assert short_place("cup is held in front of the user's face") is None and short_place("-") == "-"


def test_kitchen_window_gets_the_labelled_actions_read_back_as_the_same_classes():
    from modules.vlm_logger import parse_output
    window = {"t": 0.0, "seconds": 4.0, "text": "PLACE: sink\nSTATE: tap = on\nDID: picks up | books | drawer"}
    moments = [_epic("take", "plate", "take plate"), _epic("put", "rice", "put rice into pot", place="pot")]
    target = _W.target({"dataset": "EPIC-KITCHENS-100"}, window, moments=moments)
    assert target.splitlines()[:2] == ["PLACE: sink", "STATE: tap = on"] and "books" not in target
    acts = parse_output(target)["actions"]
    for (a, b, g), x in zip(moments, acts, strict=True):
        assert _LABELS.vocab.verb_class(x["verb"]) == g["verb_class"]
        assert g["noun_class"] in _LABELS.vocab.noun_classes(x["object"])
    assert acts[1]["where"] == "pot"


def test_home_window_keeps_qwens_other_lines_but_not_unlabelled_eating():
    window = {"t": 0.0, "seconds": 4.0, "text": "PLACE: bedroom\nDID: picks up | phone | bed\nDID: eats | apple | -\n"
                                                    "DID: holds | mirror | -"}
    target = _W.target({"dataset": "Charades-Ego"}, window, actions=[(0.0, 3.0, "c106"), (0.0, 3.0, "c156")])
    did = [ln for ln in target.splitlines() if ln.startswith("DID")]
    # Qwen's "apple" replaces the label's generic "food"; its phone line stays; "holds" is not one of the prompt's verbs
    assert did == ["DID: drinks | cup | -", "DID: picks up | phone | bed", "DID: eats | apple | -"]
    target = _W.target({"dataset": "Charades-Ego"}, window, actions=[(0.0, 3.0, "c106")])
    assert not any("eats" in ln for ln in target.splitlines())                   # Qwen's eating line without a label
