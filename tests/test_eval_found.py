# evaluation/found.py: what a diary found, next to its luck level.
import numpy as np
import pytest

from evaluation.found import Found, Labels, total


@pytest.fixture
def labels(tmp_path):
    (tmp_path / "EPIC_100_verb_classes.csv").write_text(
        "id,key,instances\n0,take,\"['pick-up']\"\n1,open,\"['open']\"\n2,drink,\"['drink']\"\n")
    (tmp_path / "EPIC_100_noun_classes.csv").write_text(
        "id,key,instances\n0,cup,\"['cup']\"\n1,fridge,\"['fridge']\"\n")
    head = "video_id,participant_id,start_timestamp,stop_timestamp,narration,verb_class,noun_class,all_noun_classes\n"
    rows = [("V1", 20, 22, "take cup", 0, 0), ("V1", 100, 102, "open fridge", 1, 1), ("V2", 10, 12, "open fridge", 1, 1)]
    (tmp_path / "EPIC_100_train.csv").write_text(head + "".join(
        f"{v},P01,00:{a // 60:02d}:{a % 60:02d}.00,00:{b // 60:02d}:{b % 60:02d}.00,{n},{vc},{nc},[{nc}]\n"
        for v, a, b, n, vc, nc in rows))
    return Labels(str(tmp_path))


def line(t, verb, obj):
    return {"t": float(t), "t_end": t + 4.0, "verb": verb, "object": obj}


CLIP = {"name": "V1_w0", "dataset": "EPIC-KITCHENS-100", "video": "V1", "start": 0.0, "length": 200.0}


def test_same_action_same_thing_right_time(labels):
    rows = [line(20, "picks up", "cup"), line(100, "opens", "fridge door")]
    f = labels.match(CLIP, rows).found()
    assert (f["actions"].found, f["actions"].labelled) == (2, 2)
    assert (f["changes"].found, f["changes"].labelled) == (1, 1)
    assert f["actions"].luck == 0
    wrong = [line(20, "picks up", "fridge"), line(20, "opens", "cup"), line(60, "opens", "fridge"), line(20, None, None)]
    assert labels.match(CLIP, wrong).found()["actions"].found == 0


def test_a_diary_that_says_everything_all_the_time_is_only_luck(labels):
    rows = [line(t, v, o) for t in range(0, 200, 4) for v, o in (("picks up", "cup"), ("opens", "fridge"))]
    f = labels.match(CLIP, rows).found()["actions"]
    assert f.found == 2 and f.above_luck == 0


def test_part_of_the_lines(labels):
    rows = [line(20, "picks up", "cup"), line(100, "opens", "fridge"), line(104, "opens", "fridge")]
    m = labels.match(CLIP, rows)
    assert m.found(np.array([True, False, False]))["actions"].found == 1
    assert m.found(np.array([False, True, True]))["changes"].found == 1                 # one moment, found once
    assert m.found(np.zeros(3, bool))["actions"].found == 0
    assert m.right_lines().tolist() == [True, True, True]


def test_joined_videos_and_minutes_that_do_not_count(labels):
    session = {"id": "s", "dataset": "EPIC-KITCHENS-100", "timeline_s": 250.0, "not_scored": [[15.0, 30.0]],
               "parts": [{"video": "V1", "from_s": 0.0, "to_s": 150.0, "at_s": 0.0},
                         {"video": "V2", "from_s": 0.0, "to_s": 100.0, "at_s": 150.0}]}
    assert [(a, b) for a, b, _ in labels.moments(session)] == [(100, 102), (160, 162)]  # V2 starts at 150 s, "take cup" is out
    f = labels.match(session, [line(160, "opens", "fridge")]).found()["actions"]
    assert (f.found, f.labelled) == (1, 2)


def test_totals_add_up():
    t = total([{"actions": Found(2, 0.5, 4)}, {"actions": Found(1, 0.5, 2), "eat": Found(1, 0, 1)}])
    assert (t["actions"].found, t["actions"].luck, t["actions"].labelled, t["eat"].found) == (3, 1.0, 6, 1)
    assert str(t["actions"]) == "3/6 (1)"
