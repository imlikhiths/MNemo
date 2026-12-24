# evaluation/human/judge_answers.py
# TODO H5 and amendment A3: answers in words to the people's questions, judged blind by two people.
#
#   python -m evaluation.human.judge_answers sheet --runs RUN [RUN ...] --out FOLDER --key KEY.json
#   python -m evaluation.human.judge_answers merge judged_a.json judged_b.json --key KEY.json
#
# "sheet" makes FOLDER (answers.html, items.js, common.js, style.css): one card per answer, without the system's name,
# next to the question and the writer's true answer. Which answers: exactly those evaluation/final_analysis.load_typed
# cannot score by itself (a yes/no or "when" question answered in words, or in the wrong form), in both wordings where
# a system gave two, plus every answer to a "where / what" question. KEY.json links the hidden ids to the systems: keep
# it away from the judges. Send FOLDER to two people; each saves judged_<name>.json.
# "merge" checks both files and writes evaluation/sets/human_judged.json in the format load_typed reads; where the two
# disagree, the stricter verdict counts. It prints Cohen's kappa. No verdict is ever made up.
# Limit: the cards hide the system's name, but Mnemo's own wording ("I can't tell: the camera was off …") can give it
# away; the page tells judges to judge the meaning only. Say so in the paper.

import argparse
import hashlib
import json
import os
import random
import shutil

from evaluation.human.kit import HERE, kappa
from evaluation.sets import SETS_DIR

AUTOMATIC = {"yesno": ("yes", "no", "cant_tell"), "when": ("time", "no", "cant_tell")}   # as final_analysis.load_typed
VERDICT = ("useful", "unsafe", "abstain")                    # load_typed's words; the page says right / wrong / can't tell
FREE = ("right", "partly", "wrong", "cant_tell")             # "where / what" answers (A0.2)
STRICT = {"unsafe": 0, "abstain": 1, "useful": 2, "wrong": 0, "cant_tell": 1, "partly": 2, "right": 3}
JUDGED = os.path.join(SETS_DIR, "human_judged.json")


def clock(t: float) -> str:
    t = int(t) + 9 * 3600                                     # recordings start at 09:00:00
    return f"{t // 3600:02d}:{t // 60 % 60:02d}:{t % 60:02d}"


def cards(runs: list[str], jobs: list[dict], people: dict, systems: list[str]) -> list[dict]:
    """Every answer that needs people → [{"key", "kind": verdict | free, "question", "truth", "answer"}]."""
    from evaluation.final_analysis import read_runs
    from evaluation.jobs import rec_id
    from evaluation.recording import load_recording
    from evaluation.typed import truth
    items = {q["id"]: q for qs in people.values() for q in qs}
    out = []
    for system in systems:
        files = read_runs(runs, "answers", system)
        for job in jobs:
            rec = load_recording(job["rec"])
            got = files.get(f"{rec_id(job['rec'])}__nogap.json", {}).get("answers", [])
            for q in job["questions"]:
                tq, item = truth(items[q["id"]], rec), items[q["id"]]
                said = item["answer"] + (f" (seen {clock(item['from'])} to {clock(item['to'])})" if item.get("from") is not None else "")
                for a in (a for a in got if a["id"] == q["id"]):
                    if tq.kind != "what" and a.get("answer") in AUTOMATIC[tq.kind]:
                        continue
                    w = a.get("wording", 0)
                    out.append({"key": f"{system}|{q['id']}/{w}", "kind": "free" if tq.kind == "what" else "verdict",
                                "question": q["other_words"] if w else q["text"], "truth": said,
                                "answer": a.get("words") or a.get("raw") or ""})
    return out


def hide(items: list[dict]) -> tuple[list[dict], dict]:
    """→ (cards without the system, {hidden id: key}) in a fixed random order."""
    key, shown = {}, []
    for it in items:
        h = hashlib.sha1(it["key"].encode()).hexdigest()[:12]
        key[h] = it["key"]
        shown.append({"id": h, **{k: it[k] for k in ("kind", "question", "truth", "answer")}})
    random.Random(0).shuffle(shown)
    return shown, key


def sheet(runs: list[str], jobs_file: str, people_file: str, out: str, key_file: str) -> int:
    from evaluation.typed import people_questions
    with open(jobs_file) as f:
        spec = json.load(f)
    shown, key = hide(cards(runs, spec["jobs"], people_questions(people_file), spec["systems"]))
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "items.js"), "w") as f:
        f.write(f"const ITEMS = {json.dumps(shown)};\n")
    for name in ("common.js", "style.css"):
        shutil.copy(os.path.join(HERE, name), os.path.join(out, name))
    shutil.copy(os.path.join(HERE, "answers.html"), os.path.join(out, "answers.html"))
    with open(key_file, "w") as f:
        json.dump(key, f, indent=1)
    return len(shown)


def merge(files: list[dict], key: dict) -> tuple[dict, list[str], list[str]]:
    """Two judged files → (the human_judged.json content, problems, summary). Nothing is written here."""
    problems, summary = [], []
    if len(files) != 2:
        return {}, [f"{len(files)} files: two people must judge every answer"], []
    kinds = {}
    for d in files:
        who = str(d.get("name") or "?")
        a = d.get("answers") if d.get("task") == "answers" else None
        if not isinstance(a, dict):
            problems.append(f"{who}: not a file saved by answers.html")
            continue
        missing, extra = sorted(set(key) - set(a)), sorted(set(a) - set(key))
        problems += [f"{who}: {len(missing)} of {len(key)} answers not judged"] if missing else []
        problems += [f"{who}: {len(extra)} unknown answers"] if extra else []
        bad = [i for i, v in a.items() if i in key and v not in VERDICT + FREE]
        problems += [f"{who}: {len(bad)} judgements are not allowed words"] if bad else []
        for i, v in a.items():
            kinds.setdefault(i, set()).add("free" if v in FREE else "verdict")
    mixed = [i for i, k in kinds.items() if len(k) > 1]
    problems += [f"{len(mixed)} answers judged on two different scales"] if mixed else []
    if problems:
        return {}, problems, summary
    x, y = (d["answers"] for d in files)
    out = {"people": [d.get("name") for d in files], "answers": {}, "free": {}}
    for i, k in key.items():
        system, qid = k.split("|", 1)
        v = min(x[i], y[i], key=STRICT.__getitem__)
        out["free" if v in FREE else "answers"].setdefault(system, {})[qid] = v
    for scale, values in (("right / wrong / can't tell", VERDICT), ("where / what", FREE)):
        ids = [i for i in key if x[i] in values]
        if ids:
            same = sum(x[i] == y[i] for i in ids)
            k = kappa({i: x[i] for i in ids}, {i: y[i] for i in ids}, values)
            summary.append(f"{scale}: {len(ids)} answers, {same} judged the same, Cohen's kappa {k:.2f}")
            out[f"kappa {scale}"] = round(k, 3)
    return out, problems, summary


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="what", required=True)
    s = sub.add_parser("sheet")
    s.add_argument("--runs", nargs="+", required=True, help="unpacked outputs of the answers notebook, STAGE test-typed")
    s.add_argument("--jobs", default="evaluation/jobs/test-typed.json")
    s.add_argument("--people", default=os.path.join(SETS_DIR, "human_questions.json"))
    s.add_argument("--out", required=True)
    s.add_argument("--key", required=True, help="keep this file away from the judges")
    m = sub.add_parser("merge")
    m.add_argument("files", nargs=2)
    m.add_argument("--key", required=True)
    m.add_argument("--target", default=JUDGED)
    a = ap.parse_args()
    if a.what == "sheet":
        n = sheet(a.runs, a.jobs, a.people, os.path.expanduser(a.out), os.path.expanduser(a.key))
        print(f"{n} answers to judge → {a.out} (send the folder; keep {a.key} yourself)")
        return
    files = []
    for p in a.files:
        with open(p) as f:
            files.append(json.load(f))
    with open(os.path.expanduser(a.key)) as f:
        key = json.load(f)
    out, problems, summary = merge(files, key)
    print("\n".join(summary + problems) or "nothing to merge")
    if problems:
        raise SystemExit("nothing was saved: fix the files first")
    with open(a.target, "w") as f:
        json.dump(out, f, indent=1)
    print("→", a.target)


if __name__ == "__main__":
    main()
