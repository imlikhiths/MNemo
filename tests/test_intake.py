# intake/: Charades-Ego labels and person splits, and the intake features (what is near the hand).

import numpy as np

from intake.charades import frame_labels, plan, read_csv
from intake.features import FEATURE_DIM, IntakeFeatures, kind_of
from modules.types import Detection, FrameObs, Hand

HDR = "id,subject,scene,quality,relevance,verified,script,objects,descriptions,actions,length,egocentric,charades_video\n"


def _ann(tmp_path):
    rows = [f"V{i}EGO,P{i % 12},Kitchen,7,7,Yes,s,o,d,{'c106 1.0 3.0;c156 2.0 6.0' if i % 2 else 'c009 0 2'},8,Yes,X"
            for i in range(60)]
    (tmp_path / "CharadesEgo_v1_train_only1st.csv").write_text(HDR + "\n".join(rows) + "\n")
    test = [f"T{i}EGO,{'P3' if i == 0 else f'Q{i % 5}'},Bedroom,7,7,Yes,s,o,d,c106 0.5 2.0,6,Yes,X" for i in range(10)]
    (tmp_path / "CharadesEgo_v1_test_only1st.csv").write_text(HDR + "\n".join(test) + "\n")
    return str(tmp_path)


def test_read_keeps_only_drink_and_eat(tmp_path):
    v = read_csv(_ann(tmp_path) + "/CharadesEgo_v1_train_only1st.csv")
    assert v[1]["segments"] == [(1.0, 3.0, "drink"), (2.0, 6.0, "eat")] and v[0]["segments"] == []


def test_plan_splits_by_person_and_test_people_are_unseen(tmp_path):
    vids = plan(_ann(tmp_path), negatives=0.5)
    people = {s: {v["subject"] for v in vids if v["split"] == s} for s in ("train", "val", "test")}
    assert not (people["train"] & people["val"]) and not (people["test"] & (people["train"] | people["val"]))
    assert "P3" not in people["test"]                                          # also in train → dropped
    train = [v for v in vids if v["split"] == "train"]
    assert sum(not v["segments"] for v in train) == round(0.5 * sum(bool(v["segments"]) for v in train))


def test_frame_labels_both_can_be_on():
    y = frame_labels(np.array([0.0, 1.5, 2.5, 5.0, 7.0]), [(1.0, 3.0, "drink"), (2.0, 6.0, "eat")])
    assert y.tolist() == [[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]]


def _hand(x, y):
    lm = np.array([[x + 0.01 * (i % 5), y + 0.01 * (i // 5)] for i in range(21)], np.float32)
    return Hand(label="Right", landmarks=lm, score=0.9)


def test_kind_features():
    assert kind_of("cup") == "container" and kind_of("sandwich") == "food" and kind_of("spoon") == "utensil"
    assert kind_of("cell phone") is None
    fx = IntakeFeatures()
    f = fx(FrameObs(t=0.0, hands=[_hand(0.5, 0.3)], detections=[Detection("cup", 0.9, (0.45, 0.25, 0.55, 0.35)),
                                                                    Detection("banana", 0.8, (0.0, 0.8, 0.1, 0.9))]))
    assert f.shape == (FEATURE_DIM,) and f[105:].tolist() == [1, 0, 0, 1, 1]        # cup at the hand, banana in view
    f = fx(FrameObs(t=0.2, hands=[_hand(0.5, 0.3)], detections=[]))
    assert f[105:].tolist() == [0, 0, 0, 0, 0]
