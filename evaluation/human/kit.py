# evaluation/human/kit.py
# Tasks that only people can do, as a folder that works offline in any browser (nothing to install):
#   moments.html     can a viewer see the person take medicine, drink or eat? (every test event, two people)
#   questions.html   write questions and true answers about the 20 home recordings (two people, half each)
#
#   python -m evaluation.human.kit build --out ~/Documents/Engram/team_kit --charades-tar CharadesEgo_v1_480.tar \
#       --adl-ann .../ADL_annotations
#   python -m evaluation.human.kit moments moments_a.json moments_b.json     agreement, and the merged result
#   python -m evaluation.human.kit questions questions_a.json questions_b.json
#
# The home recordings (folder "home" of the kit) are the small copies made by colab/home_videos.ipynb.
# The videos are research datasets: the kit is for the team only and is never published.

import argparse
import collections
import json
import os
import shutil
import subprocess

from evaluation.recording import Part, Recording
from evaluation.sets import SETS_DIR
from evaluation.truth import adl_events, charades_events, event_id

HERE = os.path.dirname(os.path.abspath(__file__))
PAGES = ("moments.html", "questions.html", "style.css", "common.js")
VISIBLE = ("clear", "hint", "no", "other")
KINDS = {"yes": 3, "no": 3, "when": 2, "what": 2}                # questions per home recording


def _load(name: str) -> list[dict]:
    with open(os.path.join(SETS_DIR, f"{name}.json")) as f:
        return json.load(f)


def intake_events(charades_ann: str, adl_ann: str) -> list[dict]:
    """Every medicine / drinking / eating event of the test recordings: {id, kind, set, file, from, to} in file seconds."""
    from model.train_small import _rec_meta
    out = []
    for s in _load("charades_sessions"):
        if s["role"] != "test":
            continue
        rec = _rec_meta(s)
        for e in charades_events(rec, charades_ann):
            if e.kind:
                mid = (e.start + e.end) / 2                          # the start can sit on the border of two videos
                p = next(p for p in rec.parts if p.at <= mid < p.at + p.length)
                out.append({"id": event_id(rec, e), "kind": e.kind, "set": "charades",
                            "file": p.video + ".mp4", "from": round(max(0.0, e.start - p.at + p.file_from), 1),
                            "to": round(min(e.end - p.at + p.file_from, p.file_to), 1)})
    for s in _load("adl_sessions"):
        part = Part(s["person"], "", 0.0, 1e5, 0.0)
        rec = Recording(s["id"], "ADL", s["person"], s["role"], [part], [part], 1e5)
        out += [{"id": event_id(rec, e), "kind": e.kind, "set": "adl", "file": s["video"],
                 "from": e.start, "to": e.end} for e in adl_events(rec, adl_ann) if e.kind]
    assert len({e["id"] for e in out}) == len(out), "two events share an id"
    return out


def build(out: str, charades_ann: str, adl_ann: str, charades_tar: str | None):
    os.makedirs(os.path.join(out, "videos"), exist_ok=True)
    os.makedirs(os.path.join(out, "home"), exist_ok=True)
    events = intake_events(charades_ann, adl_ann)
    recs = [{"id": s["id"], "file": s["video"]} for s in _load("adl_sessions")]
    with open(os.path.join(out, "events.js"), "w") as f:
        f.write(f"const EVENTS = {json.dumps(events)};\nconst RECORDINGS = {json.dumps(recs)};\n")
    for p in PAGES:
        shutil.copy(os.path.join(HERE, p), os.path.join(out, p))
    shutil.copy(os.path.join(HERE, "README.txt"), os.path.join(out, "READ ME FIRST.txt"))
    need = sorted({e["file"] for e in events if e["set"] == "charades"})
    missing = [v for v in need if not os.path.exists(os.path.join(out, "videos", v))]
    if missing and charades_tar:
        names = os.path.join(out, "names.txt")
        with open(names, "w") as f:
            f.write("".join(f"CharadesEgo_v1_480/{v}\n" for v in missing))
        subprocess.run(["tar", "-xf", charades_tar, "-C", os.path.join(out, "videos"), "--strip-components=1", "-T", names],
                       check=True)
        os.remove(names)
        missing = [v for v in missing if not os.path.exists(os.path.join(out, "videos", v))]
    print(f"{len(events)} moments, {len(need) - len(missing)} of {len(need)} videos, {len(recs)} home recordings → {out}")


def kappa(a: dict, b: dict, values=VISIBLE) -> float:
    """Cohen's kappa of two people's answers on the items both answered (1 = always the same, 0 = chance)."""
    ids = sorted(a.keys() & b.keys())
    if not ids:
        raise ValueError("the two files have no item in common")
    same = sum(a[i] == b[i] for i in ids) / len(ids)
    chance = sum((sum(a[i] == v for i in ids) / len(ids)) * (sum(b[i] == v for i in ids) / len(ids)) for v in values)
    return 1.0 if chance == 1 else (same - chance) / (1 - chance)


def merge_moments(a: dict, b: dict) -> dict:
    """{event id: answer}. When two people disagree the less visible answer counts, so we never blame the system for a
    moment that one of them could not see."""
    order = {v: i for i, v in enumerate(VISIBLE)}
    return {i: max(a[i], b[i], key=order.__getitem__) for i in sorted(a.keys() & b.keys())}


def question_problems(d: dict) -> list[str]:
    """What is missing in one person's file of questions."""
    out = []
    for rec, qs in sorted(d["data"].items()):
        n = collections.Counter(q["kind"] for q in qs)
        out += [f"{rec}: {n[k]} of {want} '{k}' questions" for k, want in KINDS.items() if n[k] != want]
        for q in qs:
            words = [set(q[k].lower().strip("?").split()) for k in ("question", "other_words")]
            if words[0] == words[1]:
                out.append(f"{rec}: both wordings use the same words: {q['question']}")
            if q["kind"] != "no" and (q["from"] is None or q["to"] is None or q["to"] < q["from"]):
                out.append(f"{rec}: no valid time: {q['question']}")
    return out


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="what", required=True)
    b = sub.add_parser("build")
    b.add_argument("--out", required=True)
    b.add_argument("--charades-ann", default="data/charades_ann/CharadesEgo")
    b.add_argument("--adl-ann", required=True)
    b.add_argument("--charades-tar", default=None)
    for name in ("moments", "questions"):
        sub.add_parser(name).add_argument("files", nargs=2)
    a = ap.parse_args()
    if a.what == "build":
        build(os.path.expanduser(a.out), a.charades_ann, os.path.expanduser(a.adl_ann), a.charades_tar)
        return
    files = []
    for p in a.files:
        with open(p) as f:
            files.append(json.load(f))
    assert all(d["task"] == a.what for d in files), f"these are not two '{a.what}' files"
    if a.what == "moments":
        x, y = (d["answers"] for d in files)
        merged = merge_moments(x, y)
        print(f"{len(x)} and {len(y)} answers, {len(merged)} in common, agreement (kappa) {kappa(x, y):.2f}")
        print(dict(collections.Counter(merged.values())))
        target = os.path.join(SETS_DIR, "human_moments.json")
        result = {"people": len(files), "kappa": round(kappa(x, y), 3), "answers": merged}
    else:
        problems = [p for d in files for p in question_problems(d)]
        print("\n".join(problems) or "no problems found")
        assert not set(files[0]["data"]) & set(files[1]["data"]), "both people wrote about the same recording"
        result = {rec: qs for d in files for rec, qs in d["data"].items()}
        print(f"{sum(map(len, result.values()))} questions about {len(result)} recordings")
        target = os.path.join(SETS_DIR, "human_questions.json")
    with open(target, "w") as f:
        json.dump(result, f, indent=1)
    print("→", target)


if __name__ == "__main__":
    main()
