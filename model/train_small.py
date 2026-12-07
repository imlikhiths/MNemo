# model/train_small.py
# Train the evaluation's small models from perception stores (model/perception_store.py), 5 seeds each. The seed with
# the best VALIDATION mean window AP becomes the model the system uses (analysis plan, sections 6 and 8).
#
#   python -m model.train_small gate   --stores <perceive out> --epic-ann data/demo --out models/small
#   python -m model.train_small intake --stores <perceive out> --charades-ann data/charades_ann/CharadesEgo \
#       --out models/small [--input pictures --pictures <intake.pictures out>]
#
# gate (HOI-TCN v2): train = epic_train_pieces, validation = epic_val_clips + validation EPIC sessions.
#   heads: pickput (EPIC verb classes take, put), state (open, close, turn-on, turn-off), any object.
# intake: train = Charades-Ego first-person videos of the train people (not the validation people),
#   validation = the validation Charades-Ego sessions. heads: medicine (c129), drink (c106), eat (c156, c065).
#   input: hand features (perception stores) or pictures (intake/pictures.py, CLIP twice a second).

import argparse
import json
import os

import numpy as np

from evaluation.recording import load_recording
from evaluation.sets import charades_people
from evaluation.truth import charades_events, epic_events

GATE_HEADS = {"pickput": {"take", "put"}, "state": {"open", "close", "turn-on", "turn-off"}}
INTAKE_HEADS = {"medicine": {"c129"}, "drink": {"c106"}, "eat": {"c156", "c065"}}


def frame_labels(times: np.ndarray, events, heads: dict) -> np.ndarray:
    y = np.zeros((len(times), len(heads)), np.float32)
    for h, verbs in enumerate(heads.values()):
        for e in events:
            if e.verb in verbs:
                y[(times >= e.start) & (times <= e.end), h] = 1.0
    return y


def charades_train_entries(ann_dir: str, negatives: float = 0.6, seed: int = 0) -> list[dict]:
    """First-person videos of the train people for the intake detector, each as a one-video recording: every video
    with medicine, drinking or eating, plus `negatives` times as many without (drawn at random, seeded)."""
    import random
    train_people, _, _, _, train_rows = charades_people(ann_dir)
    keep, codes = set(train_people), {c for v in INTAKE_HEADS.values() for c in v}
    rows = [r for r in train_rows if r["subject"] in keep and float(r["length"] or 0) > 0]
    pos = [r for r in rows if codes & {a.split()[0] for a in (r["actions"] or "").split(";") if a}]
    neg = sorted((r for r in rows if r not in pos), key=lambda r: r["id"])
    random.Random(seed).shuffle(neg)
    chosen = sorted(pos + neg[:round(negatives * len(pos))], key=lambda r: r["id"])
    return [{"id": f"charades_train_{r['id']}", "dataset": "Charades-Ego", "person": r["subject"], "role": "train",
             "parts": [{"video": r["id"], "from_s": 0.0, "to_s": float(r["length"]), "at_s": 0.0}],
             "timeline_s": float(r["length"]), "camera_off_gaps": []} for r in chosen]


def items_for(entries: list[dict], store_dir: str, events_fn, heads: dict, extractor_cls=None):
    """[(features, labels)] and [times] per visible stretch of each recording that has a perception store."""
    from model.perception_store import features_for, load
    items, times, missing = [], [], 0
    for e in entries:
        rec_id = e.get("id") or f"epic_{e['name']}"
        path = os.path.join(store_dir, rec_id + ".npz")
        if not os.path.exists(path):
            missing += 1
            continue
        store = load(path)
        rec = load_recording(e)
        evs = events_fn(rec)
        for idx, f in features_for(store, rec, extractor_cls):
            t = store["t"][idx]
            items.append((f.astype(np.float32), frame_labels(t, evs, heads)))
            times.append(t)
    return items, times, missing


PICTURE_SCALE = 10.0         # CLIP vectors have length 1, so each number is small


def picture_features(path: str) -> tuple[np.ndarray, np.ndarray]:
    """(video seconds, features) of one video from intake/pictures.py."""
    z = np.load(path)
    return z["t"].astype(float), z["vec"].astype(np.float32) * PICTURE_SCALE


def picture_items(entries: list[dict], folder: str, events_fn, heads: dict):
    """As items_for, with picture features: one stretch per visible part of each recording."""
    items, times, missing = [], [], 0
    for e in entries:
        rec = load_recording(e)
        paths = [os.path.join(folder, f"{p.video}.npz") for p in rec.visible]
        if not all(os.path.exists(x) for x in paths):
            missing += 1
            continue
        evs = events_fn(rec)
        for p, path in zip(rec.visible, paths):
            t, f = picture_features(path)
            sel = (t >= p.file_from) & (t < p.file_to)
            if sel.any():
                ts = np.array([p.session_time(x) for x in t[sel]])
                items.append((f[sel], frame_labels(ts, evs, heads)))
                times.append(ts)
    return items, times, missing


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("which", choices=["gate", "intake"])
    ap.add_argument("--stores", default=os.path.expanduser("~/Documents/Engram/datasets/features/dev"),
                    help="model.perception_store output folder (one sub-folder per set)")
    ap.add_argument("--epic-ann", default="data/demo")
    ap.add_argument("--charades-ann", default="data/charades_ann/CharadesEgo")
    ap.add_argument("--out", default="models/small")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--input", choices=["hands", "pictures"], default="hands", help="intake only")
    ap.add_argument("--pictures", default=os.path.expanduser("~/Documents/Engram/datasets/features/clip"))
    a = ap.parse_args()
    from evaluation.sets import SETS_DIR
    from model.small_tcn import save, train, window_chance

    def load_set(name):
        with open(os.path.join(SETS_DIR, f"{name}.json")) as f:
            return json.load(f)

    os.makedirs(a.out, exist_ok=True)
    if a.which == "gate":
        from modules.features import GROUPS
        heads = GATE_HEADS
        ev = lambda rec: epic_events(rec, a.epic_ann)
        tr, _, m1 = items_for(load_set("epic_train_pieces"), os.path.join(a.stores, "epic_train_pieces"), ev, heads)
        va1, vt1, m2 = items_for(load_set("epic_val_clips"), os.path.join(a.stores, "epic_val_clips"), ev, heads)
        val_sessions = [s for s in load_set("epic_sessions") if s["role"] == "val"]
        va2, vt2, m3 = items_for(val_sessions, os.path.join(a.stores, "epic_sessions"), ev, heads)
        va, vt = va1 + va2, vt1 + vt2
        groups = {k: (s.start, s.stop) for k, s in GROUPS.items()}
        extractor = None
    else:
        from intake.features import GROUPS, IntakeFeatures
        heads = INTAKE_HEADS
        ev = lambda rec: charades_events(rec, a.charades_ann)
        val_sessions = [s for s in load_set("charades_sessions") if s["role"] == "val"]
        if a.input == "pictures":
            tr, _, m1 = picture_items(charades_train_entries(a.charades_ann), a.pictures, ev, heads)
            va, vt, m2 = picture_items(val_sessions, a.pictures, ev, heads)
            groups = {"pictures": (0, 512)}
        else:
            tr, _, m1 = items_for(charades_train_entries(a.charades_ann), os.path.join(a.stores, "charades_train"), ev,
                                  heads, IntakeFeatures)
            va, vt, m2 = items_for(val_sessions, os.path.join(a.stores, "charades_sessions"), ev, heads, IntakeFeatures)
            groups = {k: (s.start, s.stop) for k, s in GROUPS.items()}
        m3 = 0
    print(f"{a.which}: {len(tr)} training stretches, {len(va)} validation stretches "
          f"(missing stores: {m1} train, {m2 + m3} val)")
    pos = np.concatenate([y for _, y in tr]).mean(axis=0)
    print("positive frame share per head:", dict(zip(heads, pos.round(4).tolist())))
    chance = window_chance(va, vt, list(heads))
    print("chance level of the validation window AP:", {k: round(v, 4) for k, v in chance.items()})
    summary = []
    for seed in range(a.seeds):
        model, hist = train(tr, va, vt, groups, list(heads), seed=seed, epochs=a.epochs)
        best = max(hist, key=lambda h: h["mean"])
        name = a.which if a.which == "gate" or a.input == "hands" else f"{a.which}_{a.input}"
        path = os.path.join(a.out, f"{name}_seed{seed}.pt")
        save(model, path, seed=seed, val=best, heads=list(heads))
        summary.append({"seed": seed, "path": path, "val": best, "params": model.count_parameters()})
        print(f"seed {seed}: best val mean window AP {best['mean']:.3f} (epoch {best['epoch']}) → {path}")
    chosen = max(summary, key=lambda s: s["val"]["mean"])
    vals = np.array([s["val"]["mean"] for s in summary])
    out = {"which": a.which, "heads": list(heads), "seeds": summary, "chosen": chosen["path"], "val_chance": chance,
           "val_mean_ap": {"mean": float(vals.mean()), "sd": float(vals.std(ddof=1)) if len(vals) > 1 else 0.0}}
    with open(os.path.join(a.out, f"{name}_summary.json"), "w") as f:
        json.dump(out, f, indent=1)
    print(f"chosen by validation: {chosen['path']} | val mean AP over seeds {out['val_mean_ap']}")


if __name__ == "__main__":
    main()
