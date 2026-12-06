# writer/data.py
# The training data of our own diary writer.
#
# Recordings: the 521 EPIC-KITCHENS training pieces (22 people, 60 s each), and about as many seconds of Charades-Ego
# first-person videos of the training people (homes, so that the writer keeps working outside kitchens): first every
# video with medicine, drinking or eating, then other videos at random. No validation or test person is used.
#
# The original Qwen first describes every window of these recordings (the "teacher" pass, evaluation/jobs.py), with the
# same prompt as the diary.

import argparse
import csv
import hashlib
import json
import os
import random
import re

import config as C
from evaluation.sets import charades_people

EPIC_SET = "epic_train_pieces"


def charades_recordings(ann_dir: str, seconds: float, seed: int = 0) -> list[dict]:
    """First-person videos of the Charades-Ego training people, about `seconds` long in total: every video with a
    medicine, drinking or eating label first, then others in a seeded random order. One recording per video."""
    from intake.charades import TRAIN_CSV
    from model.train_small import INTAKE_HEADS
    train_people, _, _, _, _ = charades_people(ann_dir)
    with open(os.path.join(ann_dir, TRAIN_CSV)) as f:
        rows = [r for r in csv.DictReader(f) if r["subject"] in set(train_people) and float(r["length"] or 0) > 0]
    codes = {c for v in INTAKE_HEADS.values() for c in v}
    intake = sorted((r for r in rows if codes & {a.split()[0] for a in (r["actions"] or "").split(";") if a}),
                    key=lambda r: r["id"])
    others = sorted((r for r in rows if r not in intake), key=lambda r: r["id"])
    random.Random(seed).shuffle(others)
    chosen, total = [], 0.0
    for r in intake + others:
        if total >= seconds:
            break
        chosen.append(r)
        total += float(r["length"])
    return [{"id": f"charades_train_{r['id']}", "dataset": "Charades-Ego", "person": r["subject"], "role": "train",
             "parts": [{"video": r["id"], "from_s": 0.0, "to_s": float(r["length"]), "at_s": 0.0}],
             "timeline_s": float(r["length"]), "camera_off_gaps": []} for r in sorted(chosen, key=lambda r: r["id"])]


def training_recordings(charades_ann: str = "data/charades_ann/CharadesEgo") -> list[dict]:
    from evaluation.jobs import load_set
    epic = load_set(EPIC_SET)
    return epic + charades_recordings(charades_ann, sum(p["length"] for p in epic))


# ── what the writer should have written for each window (evaluation plan, A0.8) ──
#
# Qwen's own PLACE and STATE lines (nobody labelled those), and DID lines from the labels. Every DID line is checked by
# reading it back with the diary's own parser and matching it with the scorer's own vocabulary (main, at the end).

GENERIC = {"food", "drink"}                                  # "eats | food" gives way to "eats | sandwich"
INTAKE_VERBS = {"eats", "drinks", "takes medicine"}
PLACE_WORDS = re.compile(r"\b(?:in|into|on|onto|inside|under|from|to)\b")
MIN_OVERLAP_S = 1.0


def overlaps(a: float, b: float, t: float, seconds: float) -> bool:
    """Is the labelled action [a, b] in the window [t, t + seconds]: at least 1 s of it, or at least half of it if it is
    shorter than 2 s? Half, so that a short action across the border of two windows is still in one of them."""
    inside = min(b, t + seconds) - max(a, t)
    return inside > 0 and inside >= min(MIN_OVERLAP_S, (b - a) / 2) - 1e-9


def words(text: str | None) -> set[str]:
    """Plain words, also without a plural ending: "glasses of water" → {glasses, glass, water, ...}."""
    out = set()
    for w in re.findall(r"[a-z]+", (text or "").lower()):
        out |= {w, w[:-2] if w.endswith("es") else w, w[:-1] if w.endswith("s") else w}
    return out


NOT_A_PLACE = {"is", "are", "held", "holding", "holds", "user", "hand", "hands", "face", "front"}


def short_place(where: str | None) -> str | None:
    """Qwen's "where", if it is a short place ("sink", "kitchen counter") and not a sentence about the hand."""
    w = (where or "").strip()
    return w if w and len(w.split()) <= 4 and not (set(re.findall(r"[a-z']+", w.lower())) & NOT_A_PLACE) else None


def last_states(text: str) -> list[str]:
    """Qwen's STATE lines, as the prompt asks for them: one per known thing (door, drawer, fridge, tap, light ...), the
    state in the LAST frame. Repeats, contradictions within one answer and unknown things ("mirror = open") are left out."""
    from modules.vlm_logger import canon_state
    last: dict[str, str] = {}
    for ln in text.splitlines():
        m = re.match(r"\s*STATE:\s*(.+?)\s*=\s*(.+?)\s*$", ln, re.I)
        if m and (key := canon_state(m.group(1), m.group(2))):
            last.pop(key[0], None)                          # the later line wins, and keeps its place in the order
            last[key[0]] = f"STATE: {m.group(1)} = {m.group(2)}"
    return list(last.values())


def did_line(verb: str, obj: str, where: str | None) -> str:
    return f"DID: {verb} | {obj} | {where or '-'}"


class Writer:
    """Turns labels and Qwen's answer for one window into the target text."""

    def __init__(self, labels, charades_ann: str = "data/charades_ann/CharadesEgo"):
        from modules.vlm_logger import VERBS
        self.labels, self.vocab, self.charades_ann = labels, labels.vocab, charades_ann
        self.verb_for: dict[int, str] = {}                  # EPIC verb class → the prompt's word for it
        for v in (x.strip() for x in VERBS.split(",")):
            c = self.vocab.verb_class(v)
            if c is not None:
                self.verb_for.setdefault(c, v)
        with open(os.path.join(os.path.dirname(__file__), "charades_lines.csv")) as f:
            self.table = {r["code"]: (r["verb"], r["object"].split("|")) for r in csv.DictReader(f)}
        self._rows: dict[str, str] | None = None

    # EPIC

    def epic_verb(self, g: dict) -> str:
        from modules.vlm_logger import canon_verb
        return self.verb_for.get(g["verb_class"]) or canon_verb(self.vocab.verb_key[g["verb_class"]].replace("-", " "))

    def epic_lines(self, moments, t: float, seconds: float, said: list[dict]) -> list[tuple]:
        out = []
        for a, b, g in moments:
            if not overlaps(a, b, t, seconds):
                continue
            obj, where = self.vocab.noun_text(g["noun_class"]), None
            if len(g["noun_order"]) > 1 and PLACE_WORDS.search(g["narration"]):
                where = self.vocab.noun_text(g["noun_order"][-1])           # "put rice into pot" → pot
            if where is None:                                                # what Qwen said about the same object
                where = next((short_place(x["where"]) for x in said if short_place(x.get("where"))
                              and g["noun_class"] in self.vocab.noun_classes(x.get("object"))), None)
            out.append((self.epic_verb(g), obj, where))
        return out

    # Charades-Ego

    def charades_actions(self, video: str) -> list[tuple[float, float, str]]:
        from intake.charades import TRAIN_CSV
        if self._rows is None:
            with open(os.path.join(self.charades_ann, TRAIN_CSV)) as f:
                self._rows = {r["id"]: r["actions"] or "" for r in csv.DictReader(f)}
        out = []
        for act in self._rows.get(video, "").split(";"):
            bits = act.split()
            if len(bits) == 3 and float(bits[2]) > float(bits[1]):
                out.append((float(bits[1]), float(bits[2]), bits[0]))
        return sorted(out)

    def charades_lines(self, actions, t: float, seconds: float, said: list[dict]) -> list[tuple]:
        out = []
        for a, b, code in actions:
            if code not in self.table or not overlaps(a, b, t, seconds):
                continue
            verb, objects = self.table[code]
            named = [o for o in objects if any(o in words(x.get("object")) for x in said)]
            obj = (named or objects)[0]
            where = "cup" if verb == "pours" else next(
                (short_place(x["where"]) for x in said if short_place(x.get("where")) and obj in words(x.get("object"))),
                None)
            out.append((verb, obj, where))
        return out

    def qwen_extras(self, said: list[dict], lines: list[tuple]) -> list[tuple]:
        """Charades-Ego labels only 157 kinds of action: Qwen's other lines stay, if no label names their object and
        they are not an eating, drinking or medicine line without such a label."""
        from modules.vlm_logger import VERBS
        allowed = {v.strip() for v in VERBS.split(",")}                     # the prompt's own verbs ("holds" is not one)
        named = set().union(*(words(o) for _, o, _ in lines)) if lines else set()
        verbs = {v for v, _, _ in lines}
        return [(x["verb"], x["object"], short_place(x.get("where"))) for x in said
                if x.get("verb") in allowed and x.get("object") and not (words(x["object"]) & named)
                and (x["verb"] not in INTAKE_VERBS or x["verb"] in verbs)]

    # one window

    def target(self, entry: dict, window: dict, moments=None, actions=None) -> str | None:
        """The text the writer should write for this window, or None when Qwen's answer has no PLACE line."""
        from modules.vlm_logger import parse_output
        text = window.get("text") or ""
        place = next((ln.strip() for ln in text.splitlines() if ln.strip().upper().startswith("PLACE:")), None)
        if place is None:
            return None
        keep = [place] + last_states(text)
        said = parse_output(text)["actions"]
        t, seconds = window["t"], window["seconds"]
        if entry["dataset"] == "EPIC-KITCHENS-100":
            lines = self.epic_lines(moments, t, seconds, said)
        else:
            lines = self.charades_lines(actions, t, seconds, said)
            lines += self.qwen_extras(said, lines)
        out, seen = [], set()
        for verb, obj, where in lines:
            key = (verb, obj)
            if key in seen or (verb in INTAKE_VERBS and obj in GENERIC
                               and any(v == verb and o not in GENERIC for v, o, _ in lines)):
                continue
            seen.add(key)
            out.append(did_line(verb, obj, where))
        return "\n".join(keep + out[:C.VLM_MAX_ACTIONS])

    def recording(self, entry: dict, diary: dict) -> list[dict]:
        moments = self.labels.moments(entry) if entry["dataset"] == "EPIC-KITCHENS-100" else None
        actions = None if moments is not None else self.charades_actions(entry["parts"][0]["video"])
        out = []
        for w in diary["windows"]:
            text = self.target(entry, w, moments, actions)
            if text is not None:
                out.append({"rec": diary_id(entry), "k": w["k"], "t": w["t"], "seconds": w["seconds"], "target": text})
        return out


def diary_id(entry: dict) -> str:
    from evaluation.jobs import rec_id
    return rec_id(entry)


def rows(windows: list[dict], text_key: str) -> list[dict]:
    """Diary rows as the scorer sees them: every DID line read back by the diary's own parser."""
    from modules.vlm_logger import parse_output
    return [{"t": w["t"], "t_end": w["t"] + w["seconds"], "verb": a["verb"], "object": a["object"]}
            for w in windows for a in parse_output(w.get(text_key) or "")["actions"]]


def load_teacher(folders: list[str]) -> dict[str, dict]:
    """The teacher pass's diaries (outputs of colab/diaries.ipynb, STAGE writer-teacher), by recording."""
    out = {}
    for folder in folders:
        for root, _, files in os.walk(folder):
            if os.path.basename(root) == "teacher":
                for f in files:
                    if f.endswith("__nogap.json"):
                        with open(os.path.join(root, f)) as fh:
                            out[f.removesuffix("__nogap.json")] = json.load(fh)
    return out


def main():
    from evaluation.found import Labels, total
    ap = argparse.ArgumentParser(description="Targets for our own diary writer, and how much of the labels they find")
    ap.add_argument("--teacher", nargs="+", required=True, help="folders with diaries/teacher/ (the teacher pass)")
    ap.add_argument("--out", required=True, help="targets.jsonl")
    ap.add_argument("--epic-ann", default="data/demo")
    ap.add_argument("--charades-ann", default="data/charades_ann/CharadesEgo")
    a = ap.parse_args()
    labels = Labels(a.epic_ann, a.charades_ann)
    writer, teacher = Writer(labels, a.charades_ann), load_teacher(a.teacher)
    entries = training_recordings(a.charades_ann)
    missing = [diary_id(e) for e in entries if diary_id(e) not in teacher]
    assert not missing, f"{len(missing)} recordings have no teacher diary, for example {missing[:3]}"
    targets, short, found = [], 0, {"targets": {"EPIC": [], "Charades-Ego": []}, "Qwen": {"EPIC": [], "Charades-Ego": []}}
    for e in entries:
        diary = teacher[diary_id(e)]
        mine = writer.recording(e, diary)
        targets += mine
        ds = "EPIC" if e["dataset"] == "EPIC-KITCHENS-100" else "Charades-Ego"
        try:
            found["targets"][ds].append(labels.match(e, rows(mine, "target")).found())
            found["Qwen"][ds].append(labels.match(e, rows([w for w in diary["windows"] if w["called"]], "text")).found())
        except ValueError:                                 # too short for a luck level: its targets are kept all the same
            short += 1
    with open(a.out, "w") as f:
        for t in targets:
            f.write(json.dumps(t, sort_keys=True) + "\n")
    with open(a.out, "rb") as f:
        digest = hashlib.sha256(f.read()).hexdigest()[:12]
    windows = sum(len(d["windows"]) for d in teacher.values())
    print(f"{len(targets)} targets from {windows} windows of {len(entries)} recordings → {a.out} (sha256 {digest})")
    print(f"found / labelled (luck level), on the TRAINING recordings ({short} too short for a luck level left out):")
    for who, by in found.items():
        for ds, per in by.items():
            print(f"  {who:8s} {ds:12s} " + ", ".join(f"{k} {v}" for k, v in total(per).items()))


if __name__ == "__main__":
    main()
