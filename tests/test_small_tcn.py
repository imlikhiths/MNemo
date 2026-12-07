# model/small_tcn.py: multi-head causal TCN; it learns a simple signal and never looks at future frames.
import numpy as np
import torch

from model.small_tcn import SmallTCN, crops, load, save, train, window_ap, window_chance

GROUPS = {"hands": (0, 4), "object": (4, 6), "ego": (6, 8)}


def _data(n, rng):
    """Head 0 is on while feature 0 is high; head 1 while feature 4 is high."""
    items, times = [], []
    for _ in range(n):
        T = 200
        f = rng.normal(0, 0.3, (T, 8)).astype(np.float32)
        y = np.zeros((T, 2), np.float32)
        for h, col in ((0, 0), (1, 4)):
            s = rng.integers(0, T - 40)
            f[s:s + 30, col] += 3.0
            y[s:s + 30, h] = 1
        items.append((f, y))
        times.append(np.arange(T) / 10.0)
    return items, times


def test_causal_output_never_depends_on_the_future():
    m = SmallTCN(GROUPS, ["a", "b"]).eval()
    x = torch.randn(1, 100, 8)
    y = x.clone()
    y[0, 60:] = torch.randn(40, 8)
    with torch.no_grad():
        assert torch.allclose(m(x)[0, :60], m(y)[0, :60], atol=1e-6)


def test_it_learns_and_saves(tmp_path):
    rng = np.random.default_rng(0)
    tr, _ = _data(30, rng)
    va, vt = _data(8, rng)
    model, hist = train(tr, va, vt, GROUPS, ["a", "b"], epochs=6, steps_per_epoch=30, log=lambda *_: None)
    assert window_ap(model, va, vt)["mean"] > 0.9
    save(model, tmp_path / "m.pt", threshold=0.5)
    m2 = load(tmp_path / "m.pt")
    assert np.allclose(m2.predict(va[0][0]), model.predict(va[0][0]), atol=1e-6) and m2.meta["threshold"] == 0.5


def test_chance_is_what_a_score_that_knows_nothing_gets():
    """The same score for every frame: window_ap gives the share of positive windows, which window_chance reports."""
    class Same:
        heads = ["a", "b"]

        def predict(self, f):
            return np.full((len(f), 2), 0.5)
    va, vt = _data(8, np.random.default_rng(1))
    ap, chance = window_ap(Same(), va, vt), window_chance(va, vt, ["a", "b"])
    assert all(abs(ap[k] - chance[k]) < 1e-12 for k in ("a", "b", "any", "mean"))
    assert 0 < chance["a"] < 1


def test_crops_pad_short_videos_at_the_start():
    f = np.ones((50, 8), np.float32)
    y = np.zeros((50, 2), np.float32)
    x, yy, m = crops([(f, y)], 128, 4, np.random.default_rng(0))
    assert x.shape == (4, 128, 8) and m[0, :78].sum() == 0 and m[0, 78:].sum() == 50


def test_items_from_a_perception_store_align_labels_with_frames(tmp_path):
    from model.perception_store import save as save_store
    from model.train_small import INTAKE_HEADS, items_for
    from intake.features import IntakeFeatures
    hdr = "id,subject,scene,quality,relevance,verified,script,objects,descriptions,actions,length,egocentric,charades_video\n"
    (tmp_path / "CharadesEgo_v1_train_only1st.csv").write_text(hdr + "V1EGO,P1,K,7,7,Yes,s,o,d,c106 1.0 2.0;c129 3.0 3.5,5,Yes,X\n")
    (tmp_path / "CharadesEgo_v1_test_only1st.csv").write_text(hdr)
    T = 50
    hands = np.zeros((T, 2, 45), np.float32)
    hands[:, 0, 0] = 1
    hands[:, 0, 3:] = np.tile(np.linspace(0.3, 0.6, 42), (T, 1))
    store = {"rec": "charades_train_V1EGO", "t": np.arange(T) / 10.0, "hands": hands, "ego": np.zeros((T, 2), np.float32),
             "fdiff": np.zeros(T, np.float32), "part": np.zeros(T, np.int32), "det_frame": np.array([0, 25]),
             "det_cls": np.array([0, 0], np.int32), "det_conf": np.array([0.9, 0.9], np.float32),
             "det_box": np.array([[0.3, 0.3, 0.4, 0.4]] * 2, np.float32), "names": np.array(["cup"]),
             "win_k": np.zeros(0, np.int32), "win_clip": np.zeros((0, 512), np.float32)}
    save_store(store, str(tmp_path / "stores" / "charades_train_V1EGO.npz"))
    entry = {"id": "charades_train_V1EGO", "dataset": "Charades-Ego", "person": "P1", "role": "train",
             "parts": [{"video": "V1EGO", "from_s": 0.0, "to_s": 5.0, "at_s": 0.0}], "timeline_s": 5.0,
             "camera_off_gaps": []}
    from evaluation.truth import charades_events
    items, times, missing = items_for([entry], str(tmp_path / "stores"), lambda r: charades_events(r, str(tmp_path)),
                                      INTAKE_HEADS, IntakeFeatures)
    assert missing == 0 and len(items) == 1
    f, y = items[0]
    assert f.shape == (50, 110) and f[0, 105] == 1.0                       # a cup is the object near the hand
    t = times[0]
    assert y[:, 1].tolist() == [1.0 if 1.0 <= x <= 2.0 else 0.0 for x in t]   # drink 1-2 s
    assert y[:, 0].tolist() == [1.0 if 3.0 <= x <= 3.5 else 0.0 for x in t]   # medicine 3-3.5 s
