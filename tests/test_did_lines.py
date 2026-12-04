# Qwen's DID lines → diary actions. Every example is a real line from the prompt test of 3 Dec 2026.
import pytest

from modules.vlm_logger import parse_output


def actions(line: str) -> list[tuple]:
    return [(a["verb"], a["object"], a["where"]) for a in parse_output("PLACE: kitchen\nDID: " + line)["actions"]]


@pytest.mark.parametrize("line, want", [
    # as asked
    ("picks up | can | kitchen counter", [("picks up", "can", "kitchen counter")]),
    ("opens | fridge | ->", [("opens", "fridge", None)]),
    ("picks up | container | -> fridge", [("picks up", "container", "fridge")]),
    # the place after an arrow used to end up inside the object
    ("picks up | plastic bag -> kitchen counter", [("picks up", "plastic bag", "kitchen counter")]),
    ("wipes | wall ->", [("wipes", "wall", None)]),
    ("walks | -> living room", [("walks", None, "living room")]),
    ("drinks | cup -> kitchen counter", [("drinks", "cup", "kitchen counter")]),
    # from one place to another: picked up FROM the first, put ON the last; a hand is not a place
    ("picks up | towel | table -> hands", [("picks up", "towel", "table")]),
    ("puts down | towel | hands -> table", [("puts down", "towel", "table")]),
    ("holds | cracker | on | plate", [("holds", "cracker", "on plate")]),
    ("puts down | keys | on fridge", [("puts down", "keys", "on fridge")]),          # "on" and "in" stay different
    # several actions on one line: all but the first used to be lost
    ("picks up | slice of bread | pink bowl -> puts down | slice of bread | pink bowl",
     [("picks up", "slice of bread", "pink bowl"), ("puts down", "slice of bread", "pink bowl")]),
    ("puts down | cup -> kitchen counter | picks up | bread -> kitchen counter",
     [("puts down", "cup", "kitchen counter"), ("picks up", "bread", "kitchen counter")]),
    ("picks up | bottle | kitchen counter -> opens cupboard -> puts down | bottle | cupboard",
     [("picks up", "bottle", "kitchen counter"), ("opens", "cupboard", None), ("puts down", "bottle", "cupboard")]),
    ("holds | notebook | on lap -> DID: holds | pen | notebook",
     [("holds", "notebook", "on lap"), ("holds", "pen", "notebook")]),
    ("walks | -> towards the door | opens the door", [("walks", None, "towards the door"), ("opens", "the door", None)]),
    # the next action names its object with "it", or not at all
    ("picks up | sandwich | -> puts down", [("picks up", "sandwich", None), ("puts down", "sandwich", None)]),
    ("picks up | box | floor -> holds it", [("picks up", "box", "floor")]),
    ("closes | fridge -> closes", [("closes", "fridge", None)]),
    # plain text
    ("moves chair -> window", [("moves", "chair", "window")]),
    ("holds phone -> window, puts down phone -> bed", [("holds", "phone", "window"), ("puts down", "phone", "bed")]),
    ("picks up water bottle -> pours water into glass -> puts down water bottle",
     [("picks up", "water bottle", None), ("pours", "water", "glass"), ("puts down", "water bottle", None)]),
    ("picks up -> bottle -> counter", [("picks up", "bottle", "counter")]),
    ("types on | laptop | keyboard", [("types on", "laptop", "keyboard")]),
    ("walks to fridge", [("walks", None, "fridge")]),
    # states written into the line, and nothing at all
    ("closes cupboard -> cupboard = closed", [("closes", "cupboard", None)]),
    ("none", []), ("not visible", []),
])
def test_real_lines(line, want):
    assert actions(line) == want


def test_it_means_the_object_before():
    assert actions("picks up | cup | table -> holds | cup | hand -> puts it down") == \
        [("picks up", "cup", "table"), ("puts down", "cup", None)]
    assert actions("turns stove on") == [("turns on", "stove", None)]


def test_nouns_that_look_like_verbs_stay_objects():
    assert actions("picks up | wipes | table") == [("picks up", "wipes", "table")]
    assert actions("picks up | drinks | fridge") == [("picks up", "drinks", "fridge")]


def test_a_loop_of_actions_on_one_line_is_cut():
    line = " -> ".join(["picks up | box | counter", "opens | box | counter", "puts down | box | counter"] * 15)
    assert [a[0] for a in actions(line)] == ["picks up", "opens", "puts down"]


def test_walking_through_rooms_keeps_every_room():
    out = parse_output("PLACE: home\nDID: walks | -> kitchen\nDID: walks | -> hallway\nDID: walks | -> kitchen")["actions"]
    assert [a["where"] for a in out] == ["kitchen", "hallway"]


def test_lines_about_the_camera_or_a_moving_hand_are_left_out():
    text = "PLACE: kitchen\n" + "\n".join(f"DID: {x}" for x in (
        "moves | camera left | -", "moves | hands | -", "holds | camera | -", "moves | hand along table | -",
        "washes | hands | sink", "picks up | camera | table", "moves | hand mixer | counter", "moves | chair | -"))
    assert [(a["verb"], a["object"]) for a in parse_output(text)["actions"]] == [
        ("washes", "hands"), ("picks up", "camera"), ("moves", "hand mixer"), ("moves", "chair")]
