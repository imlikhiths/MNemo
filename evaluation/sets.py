# evaluation/sets.py
# Freezes the data of the ENGRAM evaluation (docs/evaluation_plan.md): which recordings are for validation and which
# for test, how sessions are put together, and where the simulated camera-off gaps go. Run it once and commit the
# output. Nothing is re-drawn later: the notebooks and the analysis read evaluation/sets/*.json.
#
#   python -m evaluation.sets --epic data/demo --charades data/charades_ann/CharadesEgo \
#       --adl ~/Documents/Engram/datasets/ADL/ADL_annotations --checkpoint models/hoi_tcn.pt --out evaluation/sets
#
# Every draw is seeded, so the same inputs give the same files.
#
# Previously used EPIC pieces are rebuilt with the ORIGINAL code (tools.fetch_epic_windows.plan_random, same seeds)
# and checked against the clip names saved from those runs, so the exclusion list is exact.

import argparse
import csv
import json
import os
import random
from collections import defaultdict

SETS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sets")   # the frozen files

EPIC_TEST = ["P02", "P06", "P08", "P14", "P26"]
EPIC_VAL = ["P04", "P21", "P22", "P27", "P31"]
SEED = 2027

# EPIC pieces drawn before this plan: (participants, number, length in s, seed, what it was)
EPIC_PREVIOUS_DRAWS = [
    (EPIC_TEST, 20, 60.0, 1, "draft paper test clips (v3)"),
    (EPIC_TEST, 20, 60.0, 7, "prompt checks v4/v5"),
    (EPIC_TEST, 10, 300.0, 0, "experiment A (trigger coverage)"),
    (EPIC_VAL, 30, 60.0, 11, "threshold choice on validation people"),
]
# Clip names saved by those runs (data/kaggle_results/*/vlm_cache): the rebuilt draws must contain them.
EPIC_SAVED_NAMES = {
    1: "P02_08_w3 P02_101_w104 P02_108_w728 P02_124_w124 P06_03_w564 P06_104_w20 P06_108_w510 P06_113_w208 P08_01_w12 "
       "P08_18_w51 P08_23_w893 P08_24_w482 P14_01_w30 P14_04_w54 P14_07_w14 P14_09_w1 P26_112_w243 P26_124_w490 "
       "P26_124_w563 P26_19_w392",
    7: "P02_04_w209 P02_104_w52 P02_107_w2 P02_116_w7 P06_102_w281 P06_102_w33 P06_102_w438 P06_105_w30 P08_03_w73 "
       "P08_05_w490 P08_11_w12 P08_21_w131 P14_01_w16 P14_04_w43 P14_07_w1 P14_09_w39 P26_04_w77 P26_102_w115 "
       "P26_115_w82 P26_28_w30",
    11: "P04_07_w25 P04_102_w9 P04_119_w684 P04_12_w32 P04_18_w64 P04_23_w610 P21_01_w448 P21_01_w536 P21_03_w237 "
        "P21_03_w74 P21_04_w429 P21_04_w7 P22_05_w251 P22_104_w285 P22_105_w6 P22_110_w21 P22_111_w1204 P22_16_w823 "
        "P27_01_w132 P27_01_w42 P27_02_w55 P27_03_w30 P27_101_w545 P27_104_w287 P31_02_w83 P31_04_w21 P31_05_w172 "
        "P31_07_w185 P31_08_w490 P31_13_w376",
}
HOI_PIECE_S = 60.0                     # small-model training / validation / test pieces (tools.fetch_epic_windows)

SESSION_MIN_S, SESSION_MAX_S = 20 * 60.0, 30 * 60.0
EPIC_SESSION_GAP_S = 0.0               # videos of a session are joined back to back (Amendment A0)
CHARADES_GAP_S = 0.0                   # (Amendment A0); camera-off time = the simulated blocks only
GAP_SHARE = 0.15                       # simulated camera-off time: 15% of the recorded time, in 1-3 blocks
CLIP_S = 60.0


def _rng(*key) -> random.Random:
    return random.Random("-".join(map(str, (SEED,) + key)))


def _num(video: str) -> int:
    return int(video.split("_")[1])


def _overlaps(a0, a1, b0, b1) -> bool:
    return a0 < b1 and b0 < a1


# ── EPIC ──

def epic_inputs(epic_dir: str):
    with open(os.path.join(epic_dir, "EPIC_100_video_info.csv")) as f:
        durations = {r["video_id"]: float(r["duration"]) for r in csv.DictReader(f)}
    with open(os.path.join(epic_dir, "EPIC_100_train.csv")) as f:
        annotated = {r["video_id"] for r in csv.DictReader(f)}
    return durations, annotated


def previous_epic_pieces(epic_dir: str, checkpoint: str | None) -> list[dict]:
    """Every EPIC piece of a test or validation person used before this plan: {video, start, length, why}."""
    from model.extract_features import load_epic_segments
    from tools.fetch_epic_windows import plan_random
    durations, _ = epic_inputs(epic_dir)
    out = []
    for people, n, length, seed, why in EPIC_PREVIOUS_DRAWS:
        ns = argparse.Namespace(annotations=os.path.join(epic_dir, "EPIC_100_train.csv"),
                                verb_classes=os.path.join(epic_dir, "EPIC_100_verb_classes.csv"), participants=people)
        drawn = plan_random(load_epic_segments(ns), durations, n, length, seed)
        names = {f"{w['video']}_w{int(w['start'])}" for w in drawn}
        if seed in EPIC_SAVED_NAMES:
            missing = set(EPIC_SAVED_NAMES[seed].split()) - names
            if missing:
                raise SystemExit(f"rebuilt draw (seed {seed}) does not match the saved clips: {sorted(missing)}")
        out += [{"video": w["video"], "start": float(int(w["start"])), "length": length, "why": why} for w in drawn]
    if checkpoint:
        import torch
        ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
        for key in ("train_videos", "val_videos", "test_videos"):
            for name in ck.get(key, []):
                vid_w = name.split("__")[-1]                          # 'P02__P02_102_w38' → 'P02_102_w38'
                video, w = vid_w.rsplit("_w", 1)
                if video.split("_")[0] in EPIC_TEST + EPIC_VAL:
                    out.append({"video": video, "start": float(w), "length": HOI_PIECE_S,
                                "why": f"small-model {key.split('_')[0]} piece"})
    return out


def _not_scored(parts: list[dict], used: list[dict]) -> list[list[float]]:
    """Session-time intervals of previously used pieces: kept in the recording (it stays continuous), but no
    question or state probe is made from them."""
    out = []
    for part in parts:
        for u in used:
            if u["video"] != part["video"]:
                continue
            a, b = max(u["start"], part["from_s"]), min(u["start"] + u["length"], part["to_s"])
            if a < b:
                out.append([round(part["at_s"] + a - part["from_s"], 2), round(part["at_s"] + b - part["from_s"], 2)])
    return sorted(out)


def epic_sessions(people: list[str], per_person: int, durations: dict, annotated: set, used: list[dict],
                  role: str) -> list[dict]:
    """A session = consecutive videos of one person, joined with camera-off gaps, at least 20 and at most 30 min of
    video (the last video is cut at 30 min). Minutes used before this plan stay in, marked "not_scored"."""
    sessions = []
    for p in people:
        vids = sorted((v for v in annotated if v.startswith(p + "_") and v in durations), key=_num)
        rng, taken, made = _rng("epic-session", p), set(), 0
        for _ in range(500):
            if made == per_person or not vids:
                break
            i = rng.randrange(len(vids))
            parts, total = [], 0.0
            for v in vids[i:]:
                if v in taken:
                    break
                use = min(durations[v], SESSION_MAX_S - total)
                parts.append({"video": v, "from_s": 0.0, "to_s": round(use, 2)})
                total += use
                if total >= SESSION_MAX_S - 1e-6:
                    break
            if total < SESSION_MIN_S:
                continue
            at = 0.0
            for k, part in enumerate(parts):
                part["at_s"] = round(at, 2)
                at += part["to_s"] - part["from_s"] + (EPIC_SESSION_GAP_S if k < len(parts) - 1 else 0.0)
            taken |= {x["video"] for x in parts}
            made += 1
            sid = f"epic_{p}_s{made}"
            sessions.append({"id": sid, "role": role, "dataset": "EPIC-KITCHENS-100", "person": p, "parts": parts,
                             "recorded_s": round(total, 2), "timeline_s": round(at, 2),
                             "not_scored": _not_scored(parts, used), "camera_off_gaps": simulated_gaps(sid)})
    return sessions


def epic_clips(people: list[str], n: int, durations: dict, annotated: set, avoid_videos: set, used: list[dict],
               role: str) -> list[dict]:
    """n one-minute clips at random times, round-robin over people, never overlapping a used piece or each other."""
    busy = defaultdict(list)
    for u in used:
        busy[u["video"]].append((u["start"], u["start"] + u["length"]))
    per_p = {p: sorted((v for v in annotated if v.startswith(p + "_") and v in durations and v not in avoid_videos
                        and durations[v] >= CLIP_S), key=_num) for p in people}
    active = [p for p in people if per_p[p]]
    rng, out, fails = _rng("epic-clips", role), [], defaultdict(int)
    while len(out) < n and active:
        p = active[len(out) % len(active)]
        placed = False
        for _ in range(200):
            v = rng.choice(per_p[p])
            t0 = float(int(rng.uniform(0, durations[v] - CLIP_S)))
            if any(_overlaps(t0, t0 + CLIP_S, a, b) for a, b in busy[v]):
                continue
            busy[v].append((t0, t0 + CLIP_S))
            out.append({"name": f"{v}_w{int(t0)}", "video": v, "start": t0, "length": CLIP_S, "person": p,
                        "role": role, "dataset": "EPIC-KITCHENS-100"})
            placed = True
            break
        if not placed:
            fails[p] += 1
            active.remove(p)                       # this person has no free minute left
    return out


STATE_VERBS = {"open", "close", "turn-on", "turn-off"}        # EPIC verb class keys of state changes
PICK_PUT_VERBS = {"take", "put"}


def epic_train_people(epic_dir: str) -> list[str]:
    with open(os.path.join(epic_dir, "EPIC_100_train.csv")) as f:
        people = {r["participant_id"] for r in csv.DictReader(f)}
    return sorted(people - set(EPIC_TEST) - set(EPIC_VAL))


def epic_train_pieces(epic_dir: str, durations: dict, n_random: int = 12, n_pickput: int = 6, n_state: int = 6,
                      length: float = CLIP_S) -> list[dict]:
    """Training pieces for HOI-TCN v2, from the EPIC train people only: per person n_random ordinary minutes, plus the
    minutes with the most pick-up/put-down endings and the most open/close/turn-on/turn-off endings."""
    with open(os.path.join(epic_dir, "EPIC_100_verb_classes.csv")) as f:
        key_of = {int(r["id"]): r["key"] for r in csv.DictReader(f)}
    ends = defaultdict(lambda: defaultdict(list))                # person → kind → [(video, end time)]
    by_video = defaultdict(list)
    with open(os.path.join(epic_dir, "EPIC_100_train.csv")) as f:
        for r in csv.DictReader(f):
            key = key_of[int(r["verb_class"])]
            h, m, s = r["stop_timestamp"].split(":")
            end = int(h) * 3600 + int(m) * 60 + float(s)
            by_video[r["video_id"]].append(end)
            kind = "pickput" if key in PICK_PUT_VERBS else "state" if key in STATE_VERBS else None
            if kind:
                ends[r["participant_id"]][kind].append((r["video_id"], end))
    out = []
    for p in epic_train_people(epic_dir):
        taken = defaultdict(list)

        def free(v, t0):
            return t0 >= 0 and t0 + length <= durations[v] and not any(_overlaps(t0, t0 + length, a, a + length)
                                                                         for a in taken[v])

        def add(v, t0, why):
            taken[v].append(t0)
            out.append({"name": f"{v}_w{int(t0)}", "video": v, "start": t0, "length": length, "person": p,
                        "role": "train", "why": why, "dataset": "EPIC-KITCHENS-100"})

        for kind, n in (("state", n_state), ("pickput", n_pickput)):
            cands = []
            for v, e in ends[p][kind]:
                if v not in durations:
                    continue
                t0 = float(int(max(0.0, min(e - 2.0, durations[v] - length))))   # an event ending 2 s in
                count = sum(1 for v2, e2 in ends[p][kind] if v2 == v and t0 <= e2 <= t0 + length)
                cands.append((-count, v, t0))
            got = 0
            for _, v, t0 in sorted(set(cands)):
                if got == n:
                    break
                if free(v, t0):
                    add(v, t0, f"busiest {kind}")
                    got += 1
        vids = sorted((v for v in by_video if v.startswith(p + "_") and v in durations and durations[v] >= length),
                      key=_num)
        rng, got = _rng("epic-train", p), 0
        for _ in range(1000):
            if got == n_random or not vids:
                break
            v = rng.choice(vids)
            t0 = float(int(rng.uniform(0, durations[v] - length)))
            if free(v, t0):
                add(v, t0, "random")
                got += 1
    return out


# ── Charades-Ego ──

def charades_people(ann_dir: str, val_fraction: float = 0.15, seed: int = 0):
    """(train people, val people, test people, test rows, train rows). Same person split as intake.charades.plan."""
    from intake.charades import TEST_CSV, TRAIN_CSV, people_split
    with open(os.path.join(ann_dir, TRAIN_CSV)) as f:
        train = list(csv.DictReader(f))
    with open(os.path.join(ann_dir, TEST_CSV)) as f:
        test = list(csv.DictReader(f))
    train_people, val_people = people_split({r["subject"] for r in train}, val_fraction, random.Random(seed))
    test_people = sorted({r["subject"] for r in test} - set(train_people) - set(val_people))
    return train_people, val_people, test_people, test, train


def charades_sessions(rows: list[dict], people: list[str], role: str) -> list[dict]:
    """All first-person videos of one person, in random order, joined back to back (Amendment A0)."""
    by_p = defaultdict(list)
    for r in rows:
        if r["subject"] in people:
            by_p[r["subject"]].append(r)
    out = []
    for p in sorted(by_p):
        vids = sorted(by_p[p], key=lambda r: r["id"])
        _rng("charades-order", p).shuffle(vids)
        parts, at = [], 0.0
        for k, r in enumerate(vids):
            length = float(r["length"] or 0)
            parts.append({"video": r["id"], "from_s": 0.0, "to_s": length, "at_s": round(at, 2)})
            at += length + (CHARADES_GAP_S if k < len(vids) - 1 else 0.0)
        sid = f"charades_{p}"
        out.append({"id": sid, "role": role, "dataset": "Charades-Ego", "person": p, "parts": parts,
                    "recorded_s": round(sum(x["to_s"] for x in parts), 2), "timeline_s": round(at, 2),
                    "camera_off_gaps": simulated_gaps(sid)})
    return out


# ── ADL ──

def adl_sessions(adl_ann_dir: str) -> list[dict]:
    """The 20 ADL recordings (chest camera, own homes). Durations are filled in when the videos are read."""
    files = sorted(f for f in os.listdir(os.path.join(adl_ann_dir, "action_annotation")) if f.startswith("P_"))
    return [{"id": f"adl_{f[:-4]}", "role": "test", "dataset": "ADL", "person": f[:-4], "video": f[:-4] + ".MP4",
             "camera_off_gaps": simulated_gaps(f"adl_{f[:-4]}")} for f in files]


# ── simulated camera-off gaps ──

def simulated_gaps(session_id: str, share: float = GAP_SHARE) -> list[list[float]]:
    """1-3 blocks covering `share` of the RECORDED time, as [start, end] fractions of the recorded time, inside
    [0.05, 0.95], at least 0.02 apart."""
    rng = _rng("gaps", session_id)
    k = rng.choice([1, 2, 3])
    cuts = sorted(rng.uniform(0, 1) for _ in range(k - 1))
    shares = [(b - a) * share for a, b in zip([0.0] + cuts, cuts + [1.0])]
    shares = [max(s, 0.02) for s in shares]
    shares = [s * share / sum(shares) for s in shares]
    for _ in range(10000):
        starts = sorted(rng.uniform(0.05, 0.95 - s) for s in shares)
        blocks = [[round(s0, 4), round(s0 + s, 4)] for s0, s in zip(starts, shares)]
        if all(b[0] - a[1] >= 0.02 for a, b in zip(blocks, blocks[1:])) and blocks[-1][1] <= 0.95:
            return blocks
    raise RuntimeError(f"could not place gaps for {session_id}")


def summary(sets: dict) -> str:
    lines = ["# Frozen sets (evaluation/sets.py)", ""]
    for name, items in sets.items():
        if not isinstance(items, list) or not items:
            continue
        people = sorted({x.get("person", "") for x in items})
        rec = sum(x.get("recorded_s", x.get("length", 0)) for x in items)
        lines.append(f"- **{name}**: {len(items)} items, {len(people)} people"
                     + (f", {rec / 3600:.1f} h recorded" if rec else "")
                     + f" ({', '.join(people[:30])}{'…' if len(people) > 30 else ''})")
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epic", required=True, help="folder with EPIC_100_train.csv, _video_info.csv, _verb_classes.csv")
    ap.add_argument("--charades", required=True, help="folder with the Charades-Ego CSV files")
    ap.add_argument("--adl", required=True, help="ADL_annotations folder")
    ap.add_argument("--checkpoint", default="models/hoi_tcn.pt", help="small model (lists its pieces)")
    ap.add_argument("--out", default=SETS_DIR)
    a = ap.parse_args()

    durations, annotated = epic_inputs(a.epic)
    used = previous_epic_pieces(a.epic, a.checkpoint)
    test_sessions = epic_sessions(["P02", "P06", "P08", "P26"], 2, durations, annotated, used, "test")
    val_sessions = epic_sessions(["P04", "P22", "P27"], 1, durations, annotated, used, "val")
    in_sessions = {x["video"] for s in test_sessions + val_sessions for x in s["parts"]}
    test_clips = epic_clips(EPIC_TEST, 100, durations, annotated, in_sessions, used, "test")
    val_clips = epic_clips(EPIC_VAL, 30, durations, annotated, in_sessions, used, "val")

    _, val_people, test_people, test_rows, train_rows = charades_people(a.charades)
    sets = {
        "epic_previously_used": used,
        "epic_test_clips": test_clips,
        "epic_val_clips": val_clips,
        "epic_sessions": test_sessions + val_sessions,
        "charades_sessions": charades_sessions(test_rows, test_people, "test")
                             + charades_sessions(train_rows, val_people, "val"),
        "adl_sessions": adl_sessions(a.adl),
        "epic_train_pieces": epic_train_pieces(a.epic, durations),
    }
    os.makedirs(a.out, exist_ok=True)
    for name, items in sets.items():
        with open(os.path.join(a.out, f"{name}.json"), "w") as f:
            json.dump(items, f, indent=1)
    md = summary(sets)
    with open(os.path.join(a.out, "SUMMARY.md"), "w") as f:
        f.write(md)
    print(md)


if __name__ == "__main__":
    main()
