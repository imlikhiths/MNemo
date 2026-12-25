# evaluation/human/kit.py
# Tasks that only people can do, as a folder that works offline in any browser (nothing to install):
#   moments.html     can a viewer see the person take medicine, drink or eat? (every test event, two people)
#   questions.html   write questions and true answers about the 20 home recordings (two people, half each)
#
#   python -m evaluation.human.kit build --out ~/Documents/Engram/team_kit --charades-tar CharadesEgo_v1_480.tar \
#       --adl-ann .../ADL_annotations
#   python -m evaluation.human.kit moments moments_a.json moments_b.json     agreement, and the merged result
#   python -m evaluation.human.kit questions questions_a.json questions_b.json
#   python -m evaluation.human.kit check questions questions_a.json questions_b.json    check only, writes nothing
#   python -m evaluation.human.kit check moments moments_a.json moments_b.json          check only, with agreement
#
# "questions" and "moments" save the merged result to evaluation/sets/ only when every check passes.
#
# The home recordings (folder "home" of the kit) are the small copies made by colab/home_videos.ipynb.
# The videos are research datasets: the kit is for the team only and is never published.

import argparse
import collections
import json
import os
import re
import shutil
import subprocess

from evaluation.recording import Part, Recording, load_recording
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
    out = []
    for s in _load("charades_sessions"):
        if s["role"] != "test":
            continue
        rec = load_recording(s)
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


TIME_SLACK_S = 1.0                         # a time may lie this far past the end of the recording (rounding of the page)
FIELDS = ("kind", "question", "other_words", "answer", "from", "to")


def home_lengths() -> dict[str, float]:
    """{recording id: seconds} of the 20 test home recordings, in the page's order (P_01 … P_20)."""
    return {s["id"]: load_recording(s).timeline_s for s in _load("adl_sessions") if s["role"] == "test"}


def _norm(text) -> str:
    return " ".join(re.findall(r"[a-z0-9']+", str(text or "").lower()))


def _is_time(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def check_questions(files: list[dict], lengths: dict[str, float] | None = None) -> tuple[list[str], list[str]]:
    """Every check on the writers' files (TODO H1) → (problems, summary lines). Nothing is written.
    Per recording 10 questions (3 yes, 3 no, 2 when, 2 what), each with two different wordings ending in "?", an
    answer, and for every kind but "no" a time inside the recording; no question twice; every one of the 20 recordings
    written by exactly one person, in that person's half."""
    lengths = lengths if lengths is not None else home_lengths()
    order = list(lengths)
    problems, summary, owner = [], [], {}
    for d in files:
        who = str(d.get("name") or "?")
        if d.get("task") != "questions" or not isinstance(d.get("data"), dict):
            problems.append(f"{who}: not a file saved by questions.html (task 'questions' with 'data')")
            continue
        half = d.get("half")
        mine = set(order[:len(order) // 2]) if half == 1 else set(order[len(order) // 2:]) if half == 2 else None
        if mine is None:
            problems.append(f"{who}: half is {half!r}, not 1 or 2")
        good = [(rec, qs) for rec, qs in d["data"].items() if isinstance(qs, list)]
        if len(good) < len(d["data"]):
            problems.append(f"{who}: a recording's questions are not a list")
        broken = []
        for rec, qs in sorted(good):
            seen = {}
            if rec not in lengths:
                problems.append(f"{who}: {rec} is not one of the 20 test home recordings")
                continue
            if mine is not None and rec not in mine:
                problems.append(f"{who}: {rec} is not in half {half}")
            if rec in owner:
                problems.append(f"{rec}: written by both {owner[rec]} and {who}")
            owner[rec] = who
            for i, q in enumerate(qs, 1):
                at = f"{who}: {rec} question {i}"
                missing = [k for k in FIELDS if k not in q] if isinstance(q, dict) else list(FIELDS)
                if missing:
                    problems.append(f"{at}: missing {', '.join(missing)}")
                    broken.append(rec)
                    continue
                if q["kind"] not in KINDS:
                    problems.append(f"{at}: kind {q['kind']!r} is not one of {', '.join(KINDS)}")
                for k in ("question", "other_words", "answer"):
                    if not str(q[k] or "").strip():
                        problems.append(f"{at}: empty {k}")
                for k in ("question", "other_words"):
                    if not str(q[k] or "").strip().endswith("?"):
                        problems.append(f"{at}: the {k.replace('_', ' ')} does not end with '?'")
                if q["kind"] == "no":
                    if q["from"] is not None or q["to"] is not None:
                        problems.append(f"{at}: an 'it did not happen' question has a time")
                elif not (_is_time(q["from"]) and _is_time(q["to"])):
                    problems.append(f"{at}: the time is not a number of seconds")
                elif not 0 <= q["from"] <= q["to"] <= lengths[rec] + TIME_SLACK_S:
                    problems.append(f"{at}: time {q['from']:.0f}-{q['to']:.0f} s is outside the recording "
                                    f"(0-{lengths[rec]:.0f} s) or backwards")
                for k in ("question", "other_words"):
                    key = _norm(q[k])
                    if key and key in seen:
                        problems.append(f"{at}: '{q[k]}' was already used ({seen[key]})")
                    seen.setdefault(key, at)
        complete = {rec: qs for rec, qs in good if rec in lengths and rec not in broken}
        problems += [f"{who}: {p}" for p in question_problems({"data": complete})]
        n = sum(len(qs) for _, qs in good)
        summary.append(f"{who} (half {half}): {n} questions about {len(good)} recordings, saved {d.get('saved', '?')}")
    problems += [f"{rec}: nobody wrote questions about it" for rec in order if rec not in owner]
    return problems, summary


def check_moments(files: list[dict], events: list[dict]) -> tuple[list[str], list[str]]:
    """Every check on the two judges' files (TODO H2) → (problems, summary lines with the agreement). Nothing is
    written. Each file must judge every one of the events with one of clear / hint / no / other."""
    ids = {e["id"] for e in events}
    problems, summary, answers = [], [], []
    for d in files:
        who = str(d.get("name") or "?")
        a = d.get("answers")
        if d.get("task") != "moments" or not isinstance(a, dict):
            problems.append(f"{who}: not a file saved by moments.html (task 'moments' with 'answers')")
            continue
        missing, extra = sorted(ids - set(a)), sorted(set(a) - ids)
        bad = sorted(k for k, v in a.items() if v not in VISIBLE)
        problems += [f"{who}: {len(missing)} of {len(ids)} moments not judged, for example {missing[:3]}"] if missing else []
        problems += [f"{who}: {len(extra)} judgements of unknown moments, for example {extra[:3]}"] if extra else []
        problems += [f"{who}: {len(bad)} answers are not one of {', '.join(VISIBLE)}, for example {bad[:3]}"] if bad else []
        counts = collections.Counter(v for k, v in a.items() if k in ids)
        summary.append(f"{who}: {sum(counts.values())} of {len(ids)} judged, " +
                       ", ".join(f"{v} {counts[v]}" for v in VISIBLE) + f"; saved {d.get('saved', '?')}")
        answers.append({k: v for k, v in a.items() if k in ids and v in VISIBLE})
    if len(files) != 2:
        problems.append(f"{len(files)} files: two people must judge every moment")
    if len(answers) == 2 and answers[0].keys() & answers[1].keys():
        x, y = answers
        both = sorted(x.keys() & y.keys())
        same = sum(x[i] == y[i] for i in both)
        merged = merge_moments(x, y)
        seen = sum(v in ("clear", "hint") for v in merged.values())
        summary.append(f"agreement on {len(both)} moments: {same} the same ({100 * same / len(both):.1f}%), "
                       f"Cohen's kappa {kappa(x, y):.2f}")
        summary.append(f"merged (the less visible answer counts): {seen} of {len(merged)} visible (clear or hint)")
    return problems, summary


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="what", required=True)
    b = sub.add_parser("build")
    b.add_argument("--out", required=True)
    b.add_argument("--charades-ann", default="data/charades_ann/CharadesEgo")
    b.add_argument("--adl-ann", required=True)
    b.add_argument("--charades-tar", default=None)
    for name in ("moments", "questions"):
        x = sub.add_parser(name)
        x.add_argument("files", nargs=2)
        x.add_argument("--charades-ann", default="data/charades_ann/CharadesEgo")
        x.add_argument("--adl-ann", default=os.path.expanduser("~/Documents/Engram/datasets/ADL/ADL_annotations"))
    c = sub.add_parser("check", help="check the team's files without writing anything")
    c.add_argument("kind", choices=["questions", "moments"])
    c.add_argument("files", nargs="+")
    c.add_argument("--charades-ann", default="data/charades_ann/CharadesEgo")
    c.add_argument("--adl-ann", default=os.path.expanduser("~/Documents/Engram/datasets/ADL/ADL_annotations"))
    a = ap.parse_args()
    if a.what == "build":
        build(os.path.expanduser(a.out), a.charades_ann, os.path.expanduser(a.adl_ann), a.charades_tar)
        return
    files = []
    for p in a.files:
        with open(p) as f:
            files.append(json.load(f))
    kind = a.kind if a.what == "check" else a.what
    if kind == "questions":
        problems, summary = check_questions(files)
    else:
        problems, summary = check_moments(files, intake_events(a.charades_ann, os.path.expanduser(a.adl_ann)))
    print("\n".join(summary))
    print("\n".join(problems[:60]) + (f"\n… and {len(problems) - 60} more" if len(problems) > 60 else "")
          if problems else "no problems found")
    if a.what == "check" or problems:
        if problems and a.what != "check":
            print("nothing was saved: fix the files first")
        raise SystemExit(1 if problems else 0)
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
